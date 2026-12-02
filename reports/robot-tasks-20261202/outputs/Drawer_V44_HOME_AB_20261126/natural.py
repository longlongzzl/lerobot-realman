"""Frozen V44 from a natural reset; change the return head only after physical release."""
import sys
import random
import numpy as np
import torch
import imageio.v2 as imageio
from physical import ROOT, SHA, Physical, front_policy, front_action, make
from learn import ReturnPolicy, counters, flags, write

@torch.no_grad()
def main(mode):
    assert mode in ('absolute','current_delta')
    torch.manual_seed(761101);np.random.seed(761101);random.seed(761101)
    env=make(32);obs,_=env.reset(seed=761101)
    p=Physical(env);front=front_policy(env,obs)
    rear=ReturnPolicy().cuda().eval()
    rear.load_state_dict(torch.load(ROOT/(mode+'.pt'),weights_only=True,map_location='cuda'))
    cases=[]
    for seed in (761101,761102):
        torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
        p.absolute.zero_()
        obs,info=env.reset(seed=seed,options={'reconfigure':True})
        b=p.b;home=b.agent.robot.qpos[:,:7].clone()
        assert torch.equal(home,b._return_qpos)
        active=torch.zeros(32,device=b.device,dtype=torch.bool)
        grasp=active.clone();opened=active.clone()
        switches=torch.full((32,),-1,device=b.device,dtype=torch.long)
        c=counters(32,b.device);history=[];frames=[]
        for t in range(240):
            if t<120:
                a=front_action(front,obs,info)
            else:
                a=torch.zeros((32,8),device=b.device)
            ar=rear.mean(p.state()).tanh()
            p.absolute.copy_(active if mode=='absolute' else torch.zeros_like(active))
            a=torch.where(active[:,None],ar,a)
            obs,_,_,_,info=env.step(a)
            m=p.metrics()
            grasp |= info['handle_grasped'] & ~active & (t<120)
            opened |= info['opening_success_once'] & (t<120)
            prev={k:v.clone() for k,v in c.items()}
            flags(m,c)
            for k in c:c[k]=torch.where(active,c[k],prev[k])
            ready=(~active & (t<120) & grasp & opened & info['success'] & (m['dist']>=.06) &
                   (m['ext']>=.060) & (m['force']<.5) & ~info['handle_grasped'] & ~info['forbidden_contact_once'])
            switches[ready]=t+1
            c['open_seen'] |= ready & (m['gap']>=.080)
            active |= ready
            history.append(torch.stack((grasp,opened,active,m['error'],m['speed'],m['gap'],m['clear'],m['dist'],m['ext'],c['hold']),1).cpu().numpy())
            if t%4==0:
                rgb=obs['rgb_0'].detach()
                if rgb.shape[-1]!=3:rgb=rgb.permute(0,2,3,1)
                if rgb.is_floating_point(): rgb=(rgb.clamp(0,1)*255).byte()
                frames.append(rgb.contiguous().cpu().numpy())
        rows=dict(seed=seed,n=32,grasp=int(grasp.sum()),opened=int(opened.sum()),handoff=int(active.sum()),
                  ever_home=int((active&c['ever']).sum()),final_home=int((active&(c['hold']>=10)).sum()),
                  reclosed=int((active&c['closed_again']).sum()),recontact=int((active&c['recontact']).sum()),
                  forbidden=int((active&c['forbidden']).sum()),handoff_steps=switches.tolist(),
                  final_error_active=float(m['error'][active].median()) if active.any() else None,
                  max_controller_error=float(p.max_mapping_error))
        assert rows['max_controller_error']<2e-5
        cases.append(rows);write(mode+'_natural.json',dict(frozen_v44=SHA,cases=cases))
        h=np.stack(history);np.savez_compressed(ROOT/(mode+'_natural_'+str(seed)+'.npz'),history=h,home=home.cpu().numpy())
        success=np.flatnonzero(h[-1,:,9]>=10)
        touched=np.flatnonzero(h[-1,:,2])
        lane=int(success[0] if len(success) else touched[0] if len(touched) else 0)
        film=np.stack(frames)[:,lane]
        imageio.mimwrite(str(ROOT/(mode+'_'+str(seed)+'_lane'+str(lane)+'.mp4')),film,fps=5,codec='libx264',ffmpeg_params=['-threads','1'])
        print('NATURAL', mode, rows,flush=True)
    env.close()
if __name__=='__main__': main(sys.argv[1])

