import json,os,random
from pathlib import Path
import numpy as np
import torch
from pilot_observer import Observer as Pilot
from segment_reward import effective_distance
from mani_skill.utils.structs.pose import Pose

def reset_rng():
    random.seed(1922001)
    np.random.seed(1922001)
    torch.manual_seed(1922001)
    torch.cuda.manual_seed_all(1922001)

class Observer(Pilot):
 @torch.no_grad()
 def start(self,agent,opt,envs,vec):
    cfg=json.loads((self.work/'ADMISSION.json').read_text())
    assert cfg['training_steps_cap']==0 and not opt.state
    models={'parent':cfg['parent_checkpoint'],'waived':'/data4/py/pen_ready_ppo_waived_20261127_r1/artifacts/latest.pt'}
    weights={k:torch.load(v,map_location='cpu',weights_only=False)['model'] for k,v in models.items()}
    agent.eval()
    with np.load(cfg['recording']) as f:
        actions=torch.as_tensor(f['original_mean'],device=vec.unwrapped.device)
        ref=f['original_tcp']
    u=vec.unwrapped
    reset_rng()
    obs,info=vec.reset(seed=223011)
    rows=[]
    for t in range(178):
        if t in (161,177):
            i=int(t==177)
            assert np.max(abs(u.agent.tcp_pos[i].cpu().numpy()-ref[t,i]))<.0001
            saved=u.pen.pose.raw_pose.clone()
            q=u.agent.robot.get_qpos().clone()
            tcp=u.agent.tcp_pos.clone()
            now=u._elapsed_steps.clone()
            rng=random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all()
            def restore():
                random.setstate(rng[0]);np.random.set_state(rng[1])
                torch.set_rng_state(rng[2]);torch.cuda.set_rng_state_all(rng[3])
            frames=[]
            axis,_=u._pen_long_axis_world()
            normal=torch.stack([-axis[:,1],axis[:,0]],dim=1)
            normal=normal/normal.norm(dim=1,keepdim=True)
            for mm in (0,-20,-10,-5,5,10,20,0):
                restore()
                pos=saved.clone()
                pos[i,:2]+=mm*.001*normal[i]
                u.pen.set_pose(Pose.create_from_pq(p=pos[:,:3],q=pos[:,3:]))
                u.scene._gpu_apply_all();u.scene._gpu_fetch_all()
                inf=u.get_info()
                raw=u.get_obs(inf,unflattened=True)
                cam=next(iter(raw['sensor_data'].values()))
                rgb=cam['rgb'].clone()
                features={'state':obs['state'],'rgb_0':rgb}
                assert torch.equal(q,u.agent.robot.get_qpos()) and torch.equal(now,u._elapsed_steps)
                dist=float(effective_distance(tcp-inf['grasp_target'],axis,.0025)[i])
                row=dict(scene=i+1,mm=mm,distance_mm=dist*1000,ready=bool(dist<=.005 and inf['approach_down_score'][i]>=.95 and inf['tcp_jaw_to_pen_perp_score'][i]>=.90))
                frames.append(rgb[i].cpu().numpy().copy())
                row['changed_pixels']=int((frames[-1]!=frames[0]).any(-1).sum())
                gt=cam.get('roi_bboxes',{}).get('object')
                if gt is not None:row['true_box']=gt[i].cpu().tolist()
                for name,model in weights.items():
                    agent.load_state_dict(model,strict=True)
                    mu=agent.get_action(features,None,True)
                    enc=agent.feature_net.extractors['rgb_0']
                    row[name]=dict(closure=float(((mu[i,-1]+1)/2).clamp(0,1)),actions=mu[i].tolist(),
                         object_box=enc.last_pred_bboxes[i,1].tolist())
                rows.append(row)
            assert rows[-1]['changed_pixels']==0 and np.allclose(rows[-1]['parent']['actions'],rows[-8]['parent']['actions'])
            restore()
            self.write('PAIR_PROGRESS.json',dict(rows=rows))
        if t<177:
            obs,_,term,trunc,info=vec.step(actions[t])
            assert not term.any() and not trunc.any()
    self.write('COMPLETED.json',dict(rows=rows,zero_updates=not bool(opt.state),state_input='identical per scene',physics_steps_during_comparison=0))
    os._exit(0)
