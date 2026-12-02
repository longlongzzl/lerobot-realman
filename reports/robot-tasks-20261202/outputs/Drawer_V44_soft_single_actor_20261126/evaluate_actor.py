from pathlib import Path
import argparse,copy,json,random
import numpy as np
import torch
import imageio.v2 as imageio
from physical import ROOT,Physical,front_policy,front_action
from scene import make_scene,free_cabinet,Score,root_pose,live_grip,mapping_error

def write(file,data):
    temp=file.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2,allow_nan=False));temp.replace(file)

@torch.no_grad()
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--mass',type=float,default=5)
    a.add_argument('--tag',required=True)
    a.add_argument('--policies',nargs='+',required=True)
    a.add_argument('--arm-mode',choices=('native','tracking','workspace','envelope','endpull'),default='native')
    a.add_argument('--arm-bounds',type=Path)
    args=a.parse_args()
    if args.arm_mode in ('workspace','envelope','endpull') and not args.arm_bounds:
        a.error('work-space limits require --arm-bounds from a calibrated grasp run')
    if args.arm_mode!='native' and any(m=='passive' or m.startswith('assisted_') for m in args.policies):
        a.error('arm execution comparison requires a single-actor policy')
    if args.arm_mode=='endpull' and args.policies!=['base_current_delta']:
        a.error('the pull completion handler is calibrated for the V44 measured-delta gripper')
    if args.mass: free_cabinet(args.mass)
    torch.manual_seed(761101);random.seed(761101);np.random.seed(761101)
    env=make_scene(32,record=True);obs,info=env.reset(seed=761101)
    b=env.unwrapped;p=Physical(env);actor=front_policy(env,obs)
    limits=None
    if args.arm_mode!='native':
        from arm_execution import EndPull, bounded_arm_action
        if args.arm_bounds:
            c=json.loads(args.arm_bounds.read_text())
            limits=torch.tensor([c['low'],c['high']],device=b.device)
            if limits.shape!=(2,7) or not torch.isfinite(limits).all() or not (limits[0]<limits[1]).all():
                raise ValueError('invalid seven-joint grasp bounds')
    initial_look=copy.deepcopy(b._appearance_rng.bit_generator.state)
    assert bool(torch.as_tensor(b.door.fixed_root_link).all())==bool(not args.mass)
    n=32
    for mode in args.policies:
        learned=mode.startswith('ft_');hard=mode.startswith('assisted_')
        variant='absolute' if mode.endswith('absolute') else 'current_delta'
        if learned: actor.actor_mean.load_state_dict(torch.load(ROOT/(variant+'_actor.pt'),map_location='cuda',weights_only=True))
        elif hard:
            from learn import ReturnPolicy
            rear=ReturnPolicy().cuda().eval();rear.load_state_dict(torch.load(ROOT/('old_'+variant+'.pt'),map_location='cuda',weights_only=True))
        elif mode!='passive':
            actor=front_policy(env,obs)
        cases=[]
        for seed in ((761101,) if mode=='passive' else (761101,761102)):
            torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
            b._appearance_rng.bit_generator.state=copy.deepcopy(initial_look)
            obs,info=env.reset(seed=seed,options={'reconfigure':True})
            p=Physical(env)
            finish=EndPull(b.agent.robot.qpos[:,:7]) if args.arm_mode=='endpull' else None
            live_error=torch.zeros((),device=b.device)
            score=Score(p);active=torch.zeros(n,dtype=torch.bool,device=b.device)
            reference=root_pose(p).cpu().numpy();original_home=b._return_qpos.cpu().numpy().copy()
            p.absolute.fill_(variant=='absolute' and not hard)
            bench=[];frames=[];switches=[];actions=[]
            horizon=240
            for t in range(horizon):
                if mode=='passive':
                    action=torch.zeros((n,8),device=b.device)
                elif hard:
                    front=front_action(actor,obs,info) if t<120 else torch.zeros((n,8),device=b.device)
                    action=torch.where(active[:,None],rear.mean(p.state()).tanh(),front)
                    p.absolute.copy_(active if variant=='absolute' else torch.zeros_like(active))
                else:
                    action=front_action(actor,obs,info)
                if finish is not None:
                    action=finish.apply(action,p.arm._target_qpos,b.agent.robot.qpos[:,:7],b._return_qpos,limits,
                                        live_grip(p),info['handle_grasped'],b._drawer_extension())
                elif args.arm_mode!='native':
                    action=bounded_arm_action(action,p.arm._target_qpos,b.agent.robot.qpos[:,:7],
                                              b._return_qpos,limits,args.arm_mode)
                actions.append(action.cpu().numpy().copy())
                before=live_grip(p)
                obs,_,_,_,info=env.step(action)
                live_error=torch.maximum(live_error,mapping_error(p,before,action))
                m,_,_=score.step(p,info)
                if hard:
                    active |= ((t<120)&score.grasp&info['opening_success_once']&info['success']&(m['dist']>=.06)&
                               (m['ext']>=.060)&(m['force']<.5)&~info['handle_grasped']&~info['forbidden_contact_once'])
                switches.append(active.cpu().numpy().copy())
                row=[score.grasp,score.opened,score.released,score.hold,score.bad,m['error'],m['gap'],m['clear'],m['force'],m['ext'],b._drawer_velocity(),*score.peaks.values()]
                bench.append(torch.stack(row,dim=1).cpu().numpy())
                if t%5==0 and mode!='passive':
                    # A physical side view independent of policy-camera color jitter.
                    rgb=b.render_rgb_array()
                    frames.append(rgb[:,:,:,:3].byte().cpu().numpy().copy())
                    for obj in b._hidden_objects:obj.hide_visual()
            final=score.hold>=10
            row=dict(seed=seed,n=n,grasp=int(score.grasp.sum()),opened=int(score.opened.sum()),released=int(score.released.sum()),
                     ever=int(score.ever.sum()),final=int(final.sum()),moved=int(score.moved.sum()),bad=int(score.bad.sum()),
                     physical_root_fixed=bool(torch.as_tensor(b.door.fixed_root_link).all()),cabinet_mass=args.mass,
                     switches=int(active.sum()),policy_steps=horizon,peak_after_release={})
            for k,v in score.peaks.items():
                mask=torch.ones_like(final) if k in ('base','angle','lift') else (score.opened if k.startswith('open_') else score.released)
                values=v[mask]
                row['peak_after_release'][k]=[float(values.median()),float(torch.quantile(values,.95)),float(values.max())] if len(values) else None
            row['live_grip_target_max_error_rad']=float(live_error)
            assert row['live_grip_target_max_error_rad']<2e-5
            row['arm_execution']=args.arm_mode
            if finish is not None:
                row['handled_opening']=int((finish.reason==1).sum())
                row['handled_workspace_exit']=int((finish.reason==2).sum())
            cases.append(row);name=f'{args.tag}_{mode}'
            if args.arm_mode!='native':name+='_'+args.arm_mode
            write(ROOT/(name+'.json'),cases)
            np.savez_compressed(ROOT/(name+'_'+str(seed)+'.npz'),history=np.stack(bench),actions=np.stack(actions),
               switches=np.stack(switches),home=original_home,root=reference,
               columns=['grasp','opened','released','hold','bad','home_error','gap','clear','force_now','extension','rail_velocity',*score.peaks.keys()])
            if frames:
                lanes=np.flatnonzero(final.cpu().numpy())
                lane=int(lanes[0]) if len(lanes) else int(score.peaks['base'].argmax())
                imageio.mimwrite(str(ROOT/(name+'_'+str(seed)+'_lane'+str(lane)+'.mp4')),[f[lane] for f in frames],fps=4,codec='libx264',ffmpeg_params=['-threads','1'])
            print('EVAL',name,seed,row['grasp'],row['opened'],row['released'],row['final'],row['moved'],flush=True)
    env.close()
if __name__=='__main__':main()

