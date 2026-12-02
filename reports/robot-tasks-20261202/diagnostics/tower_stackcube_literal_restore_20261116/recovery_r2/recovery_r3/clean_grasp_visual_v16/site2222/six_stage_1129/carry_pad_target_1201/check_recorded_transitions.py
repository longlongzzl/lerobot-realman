"""Replay recorded PhysX poses and forces through the reward used by TowerFull."""
from pathlib import Path
from types import SimpleNamespace as NS
import json
import numpy as np
import torch
from literal_two_placements import StackCubeTwoPlacements
from grasp_alignment import closing_geometry

def replay(path):
    data=torch.from_numpy(np.load(path)['values'])
    n=data.shape[1]
    class Body:
        def __init__(self, k):
            raw=torch.empty(n,7)
            self.pose=NS(raw_pose=raw,p=raw[:,:3],q=raw[:,3:]);self.k=k
    left,right,pad1,pad2,tcp,red,blue,green=[Body(i) for i in range(8)]
    qpos=torch.zeros(n,13);limits=torch.zeros(1,13,2);limits[:,:,1]=.91
    arm=NS(name='wrist');floor=object()
    fcols={(5,6):15,(5,7):16,(6,7):17}
    def forces(a,b):
        normal=torch.zeros(n,3);normal[:,2]=sig[:,fcols[tuple(sorted([a.k,b.k]))]];return normal
    u=NS(num_envs=n,device='cpu',_elapsed_steps=torch.zeros(n,dtype=torch.long),
         physical_a=red,physical_b=blue,cube_c=green,gripper_links=[],table_scene=NS(table=floor),
         agent=NS(finger1_link=left,finger2_link=right,arm_joint_names=range(7),
                  robot=NS(links=[arm],get_qpos=lambda:qpos,get_qlimits=lambda:limits),
                  is_grasping=lambda a:sig[:,3 if a is red else 4].bool()),
         scene=NS(get_pairwise_contact_forces=forces),
         _compute_contact_mask=lambda links,target:sig[:,8 if target is floor else 9].bool())
    reward=StackCubeTwoPlacements(u)
    stages=[];eligible=[];old=[];actual=[];capture=[];handoff=[];parents=[];clear=[];above=[];release=[];legal=[]
    for tick,frame in enumerate(data):
        sig=frame[:,56:]
        for b in [left,right,pad1,pad2,tcp,red,blue,green]:b.pose.raw_pose.copy_(frame[:,7*b.k:7*b.k+7])
        qpos[:,7]=(1-sig[:,2])*.91
        u._elapsed_steps.fill_(tick+1)
        inf=dict(gripper_cube_contacts=sig[:,5:8].bool(),phase_current=sig[:,10].bool(),
                 ab_current=sig[:,11].bool(),ca_current=sig[:,12].bool(),success=sig[:,13].bool())
        reward.reward(None,None,inf)
        stages.append(reward.last_pair_rewards['stage'])
        clear.append(reward.last_pair_rewards['valid_release'])
        above.append(reward.over_goal.clone());release.append(reward.releasing.clone());legal.append(~reward.last_pair_rewards['collision'] & ~sig[:,8].bool())
        handoff.append(u._released_lower.ready.clone())
        # Score red and green using the reference policy's own phase independently
        # of any change in the candidate's legal release history.
        role=sig[:,14].bool();clean=~sig[:,8].bool() & ~sig[:,9].bool() & ~sig[:,6].bool() & ~torch.where(role,sig[:,5],sig[:,7]).bool()
        clean &= (sig[:,17]<.01) & torch.where(role, sig[:,10].bool() & (sig[:,15]>.05) & (sig[:,16]<.01),sig[:,15]<.01) & sig[:,0].bool()
        target=torch.where(role[:,None],green.pose.raw_pose,red.pose.raw_pose)
        half=torch.where(role,.015,.020)
        _,can,_=closing_geometry(left.pose.raw_pose,right.pose.raw_pose,target,half)
        delta=tcp.pose.p-target[:,:3]
        old.append(clean & (sig[:,2]>=.70) & (delta[:,:2].norm(dim=1)<=half) & (delta[:,2]>=-.002) & (delta[:,2]<=.028))
        actual.append(torch.where(role,sig[:,4],sig[:,3]).bool() & sig[:,0].bool())
        eligible.append(clean & can);parents.append(role)
    st=torch.stack(stages);role=torch.stack(parents);held=torch.stack(actual)
    old=torch.stack(old);can=torch.stack(eligible);out={}
    for i,color in enumerate(('red','green')):
        count=hits=old_hits=0
        for lane in range(n):
            valid=held[:,lane] & (role[:,lane]==bool(i))
            runs=valid[:-2] & valid[1:-1] & valid[2:]
            if not runs.any():continue
            first=int(torch.where(runs)[0][0])
            # Check the last 12 controls before first sustained bilateral contact.
            ix=slice(max(0,first-12),first)
            mask=(role[ix,lane]==bool(i)) & ~held[ix,lane]
            count+=1;hits+=int((can[ix,lane]&mask).any());old_hits+=int((old[ix,lane]&mask).any())
        out[color]=dict(physical_grasps=count,prior_closeable=hits,old_open_tcp=old_hits)
    misses=[]
    dispatched=torch.stack(handoff).any(0)
    legal=torch.stack(legal)
    for lane in torch.where(role.any(0) & ~dispatched)[0].tolist():
        first_green=int(torch.where(role[:,lane])[0][0]);sl=slice(0,first_green+1)
        physical=data[sl,lane,56:];red_xyz=data[sl,lane,35:38];blue_xyz=data[sl,lane,42:45]
        delta=red_xyz-blue_xyz
        drop=torch.where((physical[:-1,3]>.5)&(physical[1:,3]<.5))[0]
        last_drop=int(drop[-1]+1) if len(drop) else None
        centered_over=(delta[:,:2].norm(dim=1)<=.020)&(delta[:,2]>=.053)
        qualified_seat=(physical[:,10]>.5)&(physical[:,15]>.05)
        misses.append(dict(lane=lane,carried=bool((st[sl,lane]==3).any()),ever_over=bool(torch.stack(above)[sl,lane].any()),
               ever_release=bool(torch.stack(release)[sl,lane].any()),ever_clear=bool(torch.stack(clear)[sl,lane].any()),
               held_over=bool((centered_over&(physical[:,3]>.5)).any()),supported_ticks=int(qualified_seat.sum()),
               max_open_supported=float(physical[qualified_seat,2].max()) if qualified_seat.any() else None,
               drop=None if last_drop is None else dict(xy_mm=round(float(delta[last_drop,:2].norm())*1000,1),gap_mm=round(float(delta[last_drop,2]-.045)*1000,1),opening=round(float(physical[last_drop,2]),3),clean=bool(legal[last_drop,lane]))))
    return dict(missed_reference_upper=misses,seed=int(path.stem.split('_')[-1]),roles=out,visited_per_stage=[int((st==k).any(0).sum()) for k in range(1,7)],
                qualified_release=int(torch.stack(clear).any(0).sum()),handoff=int(torch.stack(handoff).any(0).sum()),reference_upper=int(role.any(0).sum()))
if __name__=='__main__':
    import sys
    torch.set_num_threads(2)
    print(json.dumps([replay(Path(p)) for p in sys.argv[1:]]))


