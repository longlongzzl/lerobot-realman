import os,sys,copy,random,json,runpy,itertools,subprocess,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PLAN=json.loads((ROOT/'PLAN.json').read_text())
def main():
    if 'PICK_PROBE_BRANCH' not in os.environ:
        for a,b,c in itertools.product('ON',repeat=3):
            name=a+b+c
            subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve())]+sys.argv[1:],env=dict(os.environ,PICK_PROBE_BRANCH=name),cwd=str(ROOT),check=True)
        print('PAIRED_ACTION_PROBE_COMPLETE',flush=True)
        return
    import torch,numpy as np,gymnasium as gym,task
    import lerobot_sim2real.rl.ppo_rgb as mod
    make0=gym.make
    def make(key,*args,**kwargs):
        return make0('RM75PickCubeFleet8-v1' if key=='RM75StackCube-v1' else key,*args,**kwargs)
    gym.make=make
    def run(agent,env,env_id,get_infos,device):
        nets={'O':agent,'N':copy.deepcopy(agent)}
        for key in nets:
            p=Path(PLAN[key]['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==PLAN[key]['sha']
            nets[key].load_state_dict(torch.load(p,map_location=device,weights_only=True),strict=True);nets[key].eval()
        u=env.unwrapped
        g=u.agent.controller.controllers['gripper'];arm=u.agent.controller.controllers['arm']
        assert g.config.use_delta is False and not g.config.use_target and g.config.lower==0 and g.config.upper==.91
        assert arm.config.use_delta and arm.config.use_target and u.num_envs==32
        old_step=u.step
        frame={}
        def wrapped(action):
            out=old_step(action);i=out[-1];q=u.agent.robot.get_qpos()[:,:7]
            pose=u.cube_a.pose;w,x,y,z=pose.q.unbind(-1)
            bottom=pose.p[:,2]-u.cube_half_sizes*torch.stack([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],-1).abs().sum(-1)
            clean=(i['grasp_bilateral_contact'] & (i['grasp_hold_steps']>=3) & ~i['touching_table'] & (bottom>.04) & (u.scene.get_pairwise_contact_forces(u.cube_a,u.table_scene.table).norm(dim=-1)<.05))
            frame.update(q=q.clone(),d=(q-u.rest_qpos[:7]).norm(dim=-1),clean=clean.clone(),grasp=i['grasp_ever'].clone(),cube=u.cube_a.pose.p.clone())
            return out
        u.step=wrapped
        aa,bb,cc=os.environ['PICK_PROBE_BRANCH']
        reports=[]
        with torch.no_grad():
            for seed in PLAN['seeds']:
                random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
                obs,info=env.reset(seed=seed,options={'reconfigure':True})
                init_q=u.agent.robot.get_qpos()[:,:7].clone()
                init_obj=u.cube_a.pose.p.clone()
                count=torch.zeros(32,device=device,dtype=torch.long); seen=count.bool();broken=seen.clone()
                first=count.clone();start_q=torch.zeros_like(init_q);start_obj=torch.zeros_like(init_obj);start_d=torch.zeros_like(init_q[:,0])
                for tick in range(1,321):
                    priv=get_infos(env_id,info)
                    mu={k:v.get_action(obs,private_state=priv,deterministic=True,alpha=1.) for k,v in nets.items()}
                    after=torch.cat([mu[bb][:,:7],mu[cc][:,7:]],1)
                    action=torch.where(seen[:,None],after,mu[aa]);assert action.shape==(32,8)
                    obs,_,_,_,info=env.step(action);d=frame['d'];clean=frame['clean']
                    count=torch.where(clean,count+1,0)
                    became=(~seen)&(count>=10)
                    first=torch.where(became,tick,first)
                    start_q=torch.where(became[:,None],frame['q'],start_q)
                    start_obj=torch.where(became[:,None],frame['cube'],start_obj)
                    start_d=torch.where(became,d,start_d)
                    broken|=seen & ~clean
                    seen|=became
                report=dict(seed=seed,branch=aa+bb+cc,initial_joints=init_q.tolist(),initial_cube=init_obj.tolist(),switch_joints=start_q.tolist(),switch_cube=start_obj.tolist(),tick=first.tolist(),start_error=start_d.tolist(),end_error=d.tolist(),ever_lift=seen.tolist(),end_lift=(count>=10).tolist(),continuous=(seen & ~broken).tolist(),ever_grasp=frame['grasp'].tolist())
                reports.append(report)
        (ROOT/(os.environ['PICK_PROBE_BRANCH']+'.json')).write_text(json.dumps(reports,allow_nan=False))
    mod.probe_run=run
    src=Path(mod.__file__).read_text()
    anchor='    assert args.evaluate and args.checkpoint'
    assert src.count(anchor)==1
    src=src.replace(anchor,anchor+'\n    try:\n        probe_run(agent,eval_envs,args.env_id,get_infos,device)\n    finally:\n        eval_envs.close()\n        envs.close()\n    return')
    exec(compile(src,mod.__file__,'exec'),mod.__dict__)
    runpy.run_module('lerobot_sim2real.scripts.train_ppo_rgb',run_name='__main__')
if __name__=='__main__':main()

