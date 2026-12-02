"""Frozen-PPO paired noise, native contact boundary starts; no PPO optimizer updates."""
from pathlib import Path
import json, random
import numpy as np
import torch
from pilot_observer import Observer as Base
from quality import Quality

class EmptyAdam:
    def __init__(self,agent):
        self.state={p:{k:torch.zeros_like(p) for k in ('exp_avg','exp_avg_sq')} for p in agent.parameters()}

class Finished(Exception):pass

class Observer(Base):
 @torch.no_grad()
 def start(self,agent,opt,envs,vec):
    assert opt is None
    cfg=json.loads((self.work/'ADMISSION.json').read_text())
    agent.load_state_dict(torch.load(cfg['transfer_model'],map_location='cpu',weights_only=False)['model'],strict=True)
    agent.eval()
    from neutral import initialize
    initialize(agent,EmptyAdam(agent))
    out=agent.actor_mean[-1]
    weights=out.weight[:7].clone();bias=out.bias[:7].clone()
    source=np.load(self.work/'curriculum_source.npz')
    def fix_seed():
        random.seed(1922001);np.random.seed(1922001);torch.manual_seed(1922001);torch.cuda.manual_seed_all(1922001)
    fix_seed();obs,info=vec.reset(seed=237022);u=vec.unwrapped
    assert np.array_equal(obs['rgb_0'].cpu().numpy(),source['initial_rgb'])
    states={}
    for t in range(184):
        if t in (174,183):
            force=torch.stack([u.scene.get_pairwise_contact_forces(link,u.pen).norm(dim=-1) for link in u.agent.robot.links]).amax(0)
            assert float(force.max())<.05 and not info['is_grasped'].any()
            assert (u.agent.tcp_pos-torch.as_tensor(source['tcp'][t],device=u.device)).norm(dim=-1).max()<.0005
            st=u.scene.get_sim_state()
            states[t]={g:{n:st[g][n].clone() for n in names} for g,names in [('actors',['pen','holder']),('articulations',['RM75'])]}
        if t<183:
            obs,_,term,trunc,info=vec.step(torch.as_tensor(source['action'][t],device=u.device))
            assert not term.any() and not trunc.any()
    cls=type(u);orig=cls._initialize_episode;active=174
    def reset(inst,ids,options):
        orig(inst,ids,options)
        if inst is not u:return
        assert len(ids)==16
        inst.scene.set_sim_state(states[active],ids)
        inst._pen_suspended_pose[ids]=inst.pen.pose.raw_pose[ids]
        inst._holder_reset_pose[ids]=inst.holder.pose.raw_pose[ids]
        for ctrl in inst.agent.controller.controllers.values():
            for name in ('_start_qpos','_target_qpos'):
                buf=getattr(ctrl,name,None)
                if buf is not None:buf[ids]=ctrl.qpos[ids]
    cls._initialize_episode=reset
    result=[]; initial={}; successes=0
    for draw in [62011,62022]:
        noise=torch.from_numpy(np.random.default_rng(draw).standard_normal((40,16,8)).astype(np.float32)).to(u.device)
        for active in [174,183]:
            for gain in [1.,.15]:
                fix_seed();obs,info=vec.reset(seed=237022)
                q=u.agent.robot.get_qpos()
                assert (q-states[active]['articulations']['RM75'][:,13:26]).abs().max()<1.e-5
                key=active
                if key in initial:assert torch.equal(initial[key],obs['rgb_0'])
                else:initial[key]=obs['rgb_0'].clone()
                out.weight[:7].copy_(weights*gain);out.bias[:7].copy_(bias*gain)
                quals=[Quality(draw,i) for i in range(16)]
                maxstreak=torch.zeros(16,device=u.device);streak=torch.zeros_like(maxstreak)
                for t in range(41):
                    force=torch.stack([u.scene.get_pairwise_contact_forces(k,u.pen).norm(dim=-1) for k in u.agent.robot.links]).amax(0)
                    table=torch.stack([u.scene.get_pairwise_contact_forces(k,u.table_scene.table).norm(dim=-1) for k in [u.agent.finger1_link,u.agent.finger2_link]]).amax(0)
                    items={k:info[k] for k in ('is_grasped','gripper_closed_fraction','grasp_target_dist','approach_down_score','tcp_jaw_to_pen_perp_score','arm_touching_table','self_coll','pen_center_z','success')}
                    items.update(robot_pen_force=force,finger_table_force=table,pen_lower_tip_z=info['pen_lower_tip'][:,-1])
                    arr={k:v.cpu().tolist() for k,v in items.items()}
                    pens=u.pen.pose.raw_pose.cpu().tolist()
                    for i,v in enumerate(quals):
                        r={k:val[i] for k,val in arr.items()};r.update(pen_pose=pens[i],post_step=t>0);v.observe(t-1,r)
                    streak=torch.where(info['is_grasped'],streak+1,0.)
                    maxstreak=torch.maximum(maxstreak,streak)
                    if t<40:
                        mu=agent.get_action(obs,None,True);act=mu+agent.actor_logstd.exp()*noise[t]
                        obs,_,term,trunc,info=vec.step(act);assert not term.any() and not trunc.any()
                rows=[x.result() for x in quals]
                total=sum(x['clean_first_grasp'] for x in rows);successes+=total
                result.append(dict(draw=draw,source_tick=active,arm_gain=gain,n=16,
                    native_hold=sum(x['first_grasp'] is not None for x in rows),clean=total,
                    clean_stable=sum(x['clean_first_grasp'] and x['stable10'] for x in rows),rows=rows))
                self.write('SUPPORT.json',dict(groups=result))
    cls._initialize_episode=orig
    torch.cuda.synchronize();vec.close();envs.close()
    from short_eval_2222 import PROTOCOL_FIELDS
    p=json.loads((self.work/'PROTOCOL.json').read_text())
    self.write('NATIVE_REPORT.json',dict(**{k:p[k] for k in PROTOCOL_FIELDS},episodes=128,successes=int(successes),env_closed=True,cuda_synchronized=True,passed=True))
    raise Finished()
