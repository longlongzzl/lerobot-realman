"""Continuous full-table visual PPO continuation with fixed paired evaluations."""
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
PARENT=ROOT/"out/signed_resume_72_to_96"
OUT=ROOT/"out/signed_home_10m"
BATCH=2400
TARGETS=(1000000,3000000,5000000,10000000)
MILESTONES={math.ceil(n/BATCH)*BATCH:n for n in TARGETS}
END=max(MILESTONES)
INITIAL_STEP=230400
PARENT_SHA="3bddb8ba582a388676532b1204b5f3d8fb6ae715b81c0818c9889400f4b4dc67"


def install_reward(task):
    import torch
    from resume_signed_approach import advance
    from mani_skill.utils.geometry.rotation_conversions import quaternion_to_matrix
    cls=task.RM75PourWaterDeskHomeEnv
    base_reset,base_eval,base_terms=cls._initialize_episode,cls.evaluate,cls.reward_terms
    def reset(self,env_idx,options):
        base_reset(self,env_idx,options)
        if not hasattr(self,"_reach_stamp"):
            n=self.num_envs
            self._reach_stamp=torch.full((n,),-1,dtype=torch.long,device=self.device)
            self._reach_origin=torch.zeros((n,3),device=self.device)
            self._reach_best=torch.zeros(n,device=self.device)
            self._reach_credit=torch.zeros(n,device=self.device)
        self._reach_stamp[env_idx]=-1
        self._reach_credit[env_idx]=0
    def evaluate(self):
        i=base_eval(self)
        initial=self._reach_stamp<0
        fresh=self._reach_stamp!=self._elapsed_steps
        target=self.bottle.pose.p+.09*quaternion_to_matrix(self.bottle.pose.q)[:,:,2]
        center=(self.agent.finger1_pad.pose.p+self.agent.finger2_pad.pose.p)*.5
        self._reach_origin=torch.where(initial[:,None],target,self._reach_origin)
        d=torch.maximum(i["grasp_center_dist"],(center-self._reach_origin).norm(dim=-1))
        best=torch.where(initial,d,self._reach_best)
        self._reach_best,credit=advance(best,d,fresh & ~initial & ~i["grasped_once"] & ~i["fail"] & ~i["success"])
        self._reach_credit=torch.where(fresh,credit,self._reach_credit)
        self._reach_stamp=self._elapsed_steps.clone()
        i["new_approach"]=self._reach_credit.clone()
        return i
    def terms(self,info,action):
        return dict(base_terms(self,info,action),new_approach=info["new_approach"])
    cls.evaluate,cls._initialize_episode,cls.reward_terms=evaluate,reset,terms


def worker():
    import torch
    import train_home_policy as hp
    from pour_milestones import measure
    task,kw,_=hp.prepare()
    install_reward(task)
    import ppo_parent19 as p
    manifest=json.loads((PARENT/"run_manifest.json").read_text())
    assert hp.sha(Path(p.__file__))==manifest["ppo_sha"]
    assert hp.sha(Path(task.__file__))==manifest["task_sha"] and hp.sha(ROOT/"full_table_layout.py")==manifest["layout_sha"]
    assert hp.sha(PARENT/"latest.pt")==PARENT_SHA
    ck=OUT/"latest.pt" if (OUT/"latest.pt").exists() else PARENT/"latest.pt"
    saved=torch.load(ck,map_location="cpu",weights_only=True)
    start=saved["policy_steps"]
    iteration=saved["iteration"]
    assert INITIAL_STEP<=start<=END and start==iteration*BATCH
    opt_steps=max(int(state["step"]) for state in saved["optimizer"]["state"].values())
    if start==INITIAL_STEP:
        assert opt_steps==4588
    assert all(torch.isfinite(t).all() for t in saved["model"].values())
    assert all(torch.isfinite(t).all() for s in saved["optimizer"]["state"].values() for t in s.values() if torch.is_tensor(t))
    args=p.PPOArgs()
    for k,v in manifest["args"].items():
        setattr(args,k,v)
    assert args.env_kwargs==json.loads(json.dumps(kw)) and args.num_steps*args.num_envs==BATCH
    args.env_kwargs=kw
    args.checkpoint=str(ck)
    args.exp_name="pour_home_10m"
    args.seed=hp.SEED+iteration
    args.total_timesteps=END
    hp.write_json("configuration.json",dict(args=vars(args),parent_ckpt=str(PARENT/"latest.pt"),parent_sha=PARENT_SHA,
        actual_milestones={str(requested):actual for actual,requested in MILESTONES.items()},source=hp.sha(Path(__file__)),
        eval_source=hp.sha(ROOT/"pour_milestones.py"),initial_policy_steps=INITIAL_STEP))
    hp.append("starts.jsonl",dict(time=time.time(),checkpoint=str(ck),sha=hp.sha(ck),step=start,
                                  iteration=iteration,adam_steps=opt_steps,rollout_seed=args.seed))
    source=Path(p.__file__).read_text()
    def edit(old,new):
        nonlocal source
        assert source.count(old)==1,old
        source=source.replace(old,new)
    edit("    eval_envs = ManiSkillVectorEnv(eval_envs,", "    milestone_env = eval_envs\n    eval_envs = ManiSkillVectorEnv(eval_envs,")
    edit("agent.load_state_dict(torch.load(args.checkpoint))",'agent.load_state_dict(_saved["model"],strict=True)\n        optimizer.load_state_dict(_saved["optimizer"])')
    edit("    global_step = 0",f"    global_step = {start}")
    edit("for iteration in range(1, args.num_iterations + 1):",
         f"measure_if_due(agent,milestone_env,global_step)\n    for iteration in range({iteration+1}, args.num_iterations + 1):")
    edit("if iteration % args.eval_freq == 1:", "if False:")
    edit('infos["final_private_state"] = next_private_state[done_mask]',
         'infos["final_private_state"] = get_infos(args.env_id, infos["final_info"])[done_mask]')
    edit('        for step in range(0, args.num_steps):\n',
         f'        if iteration > {iteration+1} and (iteration-1) % 12 == 0:\n            next_obs, infos = envs.reset(options={{"reconfigure":True}})\n            next_done.zero_()\n        for step in range(0, args.num_steps):\n')
    edit('        print("SPS:",', '        save_update(iteration,global_step,agent,optimizer,float(approx_kl),milestone_env)\n        print("SPS:",')
    edit('    envs.close()\n    if logger is not None: logger.close()',
         '    if logger is not None: logger.close()\n    torch.cuda.synchronize()\n    print("LONG_RUN_FINISHED",flush=True)\n    os._exit(0)')
    def measure_if_due(agent,flat,step):
        if step!=INITIAL_STEP and step not in MILESTONES:
            return
        path=OUT/("eval_%09d.json"%step)
        if path.exists():
            rec=json.loads(path.read_text())
            assert rec["policy_steps"]==step and rec["episodes"]==48 and rec["paired_starts"]==37
        else:
            rec=measure(agent,flat,OUT,step)
        if step==INITIAL_STEP:
            assert rec["within_5cm"]==0 and rec["changed_direction_correctly"]==0
            assert abs(rec["closest_median_cm"]-13.449724)<.1,rec["closest_median_cm"]
    last_adam=opt_steps
    def save_update(it,step,agent,opt,kl,flat):
        nonlocal last_adam
        adam=max(int(state["step"]) for state in opt.state.values())
        assert step==it*BATCH and adam>last_adam and math.isfinite(kl)
        last_adam=adam
        if it==iteration+1 or it%12==0 or step in MILESTONES:
            tmp=OUT/"latest.tmp"
            torch.save(dict(model=agent.state_dict(),optimizer=opt.state_dict(),policy_steps=step,iteration=it),tmp)
            tmp.replace(OUT/"latest.pt")
        if step in MILESTONES:
            milestone=OUT/("checkpoint_%09d.pt"%step)
            if not milestone.exists():
                os.link(OUT/"latest.pt",milestone)
        hp.append("updates.jsonl",dict(time=time.time(),pid=os.getpid(),iteration=it,policy_steps=step,adam_steps=adam,approx_kl=kl))
        measure_if_due(agent,flat,step)
    os.chdir(OUT)
    namespace=p.__dict__
    exec(compile(source,p.__file__,"exec"),namespace)
    namespace.update(_saved=saved,get_infos=task.private_info,measure_if_due=measure_if_due,save_update=save_update)
    namespace["train"](args)


def supervise():
    import run_home_pilot as gpu
    OUT.mkdir(exist_ok=True)
    with (OUT/"only_one.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/"status.json").exists() and json.loads((OUT/"status.json").read_text())["status"]=="completed":
            return
        state=gpu.reserve()
        lease=gpu.LEASES/("gpu%d_pour_home_10m"%state["gpu_index"])
        lease.mkdir(exist_ok=True)
        state.update(status="starting",pid=os.getpid(),run=str(OUT),target=END)
        def persist():
            gpu.write(OUT/"status.json",state)
            gpu.write(lease/"owner.json",state)
        persist()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=state["gpu_uuid"],POUR_OUTPUT=str(OUT),TMPDIR=str(ROOT/"tmp"),
                 OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1",
                 NO_ALBUMENTATIONS_UPDATE="1",NVIDIA_TF32_OVERRIDE="0",MPLCONFIGDIR=str(ROOT/"tmp/mpl"))
        try:
            for attempt in range(3):
                path=OUT/("train_%s_%d.log"%(time.strftime("%Y%m%dT%H%M%S"),os.getpid()))
                with path.open("x") as log:
                    proc=subprocess.Popen([sys.executable,"-Bu",__file__,"worker"],cwd=ROOT,env=env,
                                          stdout=log,stderr=subprocess.STDOUT)
                    state.update(status="train",worker_pid=proc.pid,log=str(path),attempt=attempt+1)
                    persist()
                    while proc.poll() is None:
                        used=sum(int(m) for pid,m in gpu.smi("pid,used_memory","compute-apps") if pid==str(proc.pid) and m.isdigit())
                        state["peak_mib"]=max(state.get("peak_mib",0),used)
                        if used>gpu.BUDGET or shutil.disk_usage(ROOT).free<5*2**30:
                            proc.terminate()
                            proc.wait()
                            raise RuntimeError("GPU or disk headroom exceeded")
                        time.sleep(6)
                    if proc.returncode==0:
                        assert all((OUT/("eval_%09d.json"%s)).exists() and (OUT/("checkpoint_%09d.pt"%s)).exists() for s in MILESTONES)
                        state["status"]="completed"
                        return
                    state.update(last_exit=proc.returncode)
                    if not (OUT/"latest.pt").exists() or attempt==2:
                        raise RuntimeError(f"training exited {proc.returncode}, see {path}")
                    time.sleep(10)
        except BaseException as exc:
            state.update(status="failed",error=repr(exc))
            raise
        finally:
            state["worker_pid"]=None
            persist()
            gpu.write(lease/"owner.json",dict(state,status="idle"))


if __name__=="__main__":
    worker() if sys.argv[-1]=="worker" else supervise()
