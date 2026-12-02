"""Reward signed physical approach to the same bottle before first grasp."""
import os, sys, json, subprocess, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def advance(best, distance, eligible):
    import torch
    new=torch.where(eligible,distance,best)
    return new,36*(best-new)

def worker():
    import torch
    import signed_low_lr_runtime as hp
    from mani_skill.utils.geometry.rotation_conversions import quaternion_to_matrix
    task,kw,_=hp.prepare()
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
    ck=ROOT/"out/signed_approach_96/latest.pt"
    assert json.loads((ck.parent/"status.json").read_text())["status"]=="failed"
    hp.write_json("reward_change.json",dict(dense_per_new_metre=36,normalized_per_new_cm=.09,source_sha=hp.sha(Path(__file__)),control="reach_progress_48",signed=True))
    hp.SEED += 72
    hp.ROUNDS=96
    hp.train(task,kw,ck)

def launch():
    import fcntl
    import shutil
    import run_home_pilot as guard
    base=json.loads((ROOT/"current.json").read_text())
    ref=Path(base["run"])
    results=[json.loads(l) for l in (ref/"evaluation.jsonl").read_text().splitlines()]
    evidence=json.loads((ref/"approach_probe/approach_diagnosis.json").read_text())["summary"]
    assert max(x["policy_steps"] for x in results)>=57600 and evidence["closed_outside_50mm"]==16
    assert evidence["stable_grasp"]==0 and evidence["within_50mm"]==0
    out=ROOT/"out/signed_low_lr_72_to_96"
    out.mkdir(exist_ok=True)
    with (out/"only_one.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        original=guard.smi
        def devices(q,table="gpu"):
            rows=original(q,table)
            if table=="gpu" and q.startswith("index,uuid") and base["status"]=="train":
                return [r for r in rows if int(r[0])!=base["gpu_index"]]
            return rows
        guard.smi=devices
        st=guard.reserve()
        st.update(status="train",pid=os.getpid(),task="signed approach low LR matched comparison",run=str(out))
        lease=guard.LEASES/("gpu%d_pour_signed_low_lr_20261202"%st["gpu_index"])
        lease.mkdir(exist_ok=True)
        def save():guard.write(lease/"owner.json",st);guard.write(out/"status.json",st)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=st["gpu_uuid"],POUR_OUTPUT=str(out),TMPDIR=str(ROOT/"tmp"),
            OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1",
            NO_ALBUMENTATIONS_UPDATE="1",NVIDIA_TF32_OVERRIDE="0",MPLCONFIGDIR=str(ROOT/"tmp/mpl"))
        try:
            with (out/"train.log").open("x") as log:
                proc=subprocess.Popen([sys.executable,"-Bu",__file__,"worker"],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                st["worker_pid"]=proc.pid;save()
                while proc.poll() is None:
                    used=sum(int(m) for pid,m in original("pid,used_memory","compute-apps") if pid==str(proc.pid) and m.isdigit())
                    st["peak_mib"]=max(st.get("peak_mib",0),used);save()
                    if used>guard.BUDGET or shutil.disk_usage(ROOT).free<5*2**30:
                        proc.terminate();proc.wait();raise RuntimeError("comparison resource budget")
                    time.sleep(4)
                if proc.returncode:raise RuntimeError(f"worker exit {proc.returncode}")
            assert "PILOT_FINISHED" in (out/"train.log").read_text(errors="replace")[-16384:]
            st["status"]="completed"
        except BaseException as e:
            st.update(status="failed",error=repr(e));raise
        finally:
            st["worker_pid"]=None;save();guard.write(lease/"owner.json",dict(st,status="idle"))

if __name__=="__main__":
    if sys.argv[-1]=="worker":worker()
    else:launch()
