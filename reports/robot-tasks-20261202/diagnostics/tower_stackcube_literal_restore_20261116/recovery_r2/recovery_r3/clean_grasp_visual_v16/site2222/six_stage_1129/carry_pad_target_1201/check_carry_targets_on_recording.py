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
    samples=[[],[]]
    captures=[set(),set()]
    stacked=[]
    for tick,frame in enumerate(data):
        sig=frame[:,56:]
        for b in [left,right,pad1,pad2,tcp,red,blue,green]:b.pose.raw_pose.copy_(frame[:,7*b.k:7*b.k+7])
        qpos[:,7]=(1-sig[:,2])*.91
        u._elapsed_steps.fill_(tick+1)
        inf=dict(gripper_cube_contacts=sig[:,5:8].bool(),phase_current=sig[:,10].bool(),
                 ab_current=sig[:,11].bool(),ca_current=sig[:,12].bool(),success=sig[:,13].bool())
        reward.reward(None,None,inf)
        fields=reward.last_pair_rewards
        upper=sig[:,14].bool()
        # Use only matching active roles in the recorded trajectory and in the
        # new reward, so a red target cannot leak into the green measurements.
        for role in (0,1):
            gate=(reward.carrying & sig[:,0].bool() & (upper==role)
                  & (u._released_lower.ready==role) & (fields['stage']==3+3*role))
            if gate.any():
                obj=green if role else red
                target=reward.ca._compute_stack_target_pos() if role else reward.ab._compute_stack_target_pos()
                target_offset=fields['placement_pad_target']-target
                actual_offset=fields['pad_center']-obj.pose.p
                slip=(target_offset-actual_offset).norm(dim=-1)
                src_error=fields['cube_error']
                pad_error=fields['pad_error']
                assert torch.all(fields['carry_distance'][gate]>=src_error[gate])
                assert torch.all(fields['carry_distance'][gate]>=pad_error[gate])
                start=gate & fields['grasp_captured']
                if start.any():assert float(slip[start].max())<2e-6
                captures[role].update(torch.where(gate)[0].tolist())
                samples[role].append(torch.stack((target_offset.norm(dim=-1),slip,fields['carry_distance']-src_error),-1)[gate].numpy()*1000)
        stacked.append(reward.last_pair_rewards['full_ordered'].clone())
    result=[]
    for role,rows in enumerate(samples):
        if rows:
            arr=np.concatenate(rows)
            result.append(dict(role=['red','green'][role],episodes=len(captures[role]),ticks=len(arr),medians_mm=np.median(arr,axis=0).round(3).tolist(),p95_mm=np.percentile(arr,95,axis=0).round(3).tolist()))
    return dict(seed=int(path.stem.split('_')[-1]),roles=result,ordered_success_episodes=int(torch.stack(stacked).any(0).sum()))

if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path('D:/codex_project/机器人/tmp/tower_pad_trace_20261201')
    paths=sorted(root.glob('jaw_*.npz'))
    assert len(paths)==3
    print(json.dumps(dict(frozen='1127 CP2441',episodes=96,fields=['captured_pad_offset','rigid_grasp_residual','extra_error_vs_cube_only'],unit='mm',scenes=[replay(path) for path in paths])))
