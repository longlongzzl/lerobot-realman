import ast
from pathlib import Path
h=Path(__file__).resolve().parent
s=(h/'queue_six_final_movie.py').read_text()
s=s.replace('eval_tower_sixstage_ppo_final_movie_2222_20261201_r1','eval_tower_pad_closure_physics_2222_20261201_r3')
s=s.replace("D=BASE/'codex_tower_open_plateau_ppo_s1_2222_20261130_r2'","D=BASE/'codex_tower_pad_closure_s1_2222_20261201_r3'")
s=s.replace("cp=D/'artifacts/native/milestone_2441.pt'","cp=weights/'artifacts/native/milestone_2441.pt'").replace("ev=json.loads((D/'artifacts","ev=json.loads((weights/'artifacts")
s=s.replace("ev['reward_version']=='tower_six_stage_open_plateau_v2'","ev['reward_version']=='tower_green_postlift_red_topple_v1'")
s=s.replace('48811d8c8ebf6c2e9c08246a5051ba97170248ed5b25607597ff6100918c21a1','90d9fe4b7552ae90589568c872735a38986755c5c435ec69f80f4ccc541947f2').replace('8a37f2b066199aa8ce3c2b63f587e850f6b573cb0766b4910279015a2a439f71','b924dc09ee06c826e8c45f3037584660635068f7826a448f3ed4a3cbebe3afd8')
s=s.replace("seeds=fixed[:1]","seeds=[30001,30002,554063,30004]").replace("version='Tower-six-stage-open-plateau-PPO-final'","version='Tower-pad-closure-physics-v3'").replace('Frozen final six-stage PPO checkpoint from HOME; measure physical reach, actual opening, alignment and grasp.','Frozen 1127 on the corrected reward; from HOME measure natural transitions and fixed-arm physical closure.')
old=next(n.value.value for n in ast.parse(s).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='native_code')
v=old.replace('    release_trace=[]','''    release_trace=[]
    probe=torch.full((32,),-1,device=u.device,dtype=torch.long)
    q_hold=torch.zeros((32,7),device=u.device)
    held_run=torch.zeros_like(probe);success3=torch.zeros_like(active);had_contact=torch.zeros_like(active)
    finger_at_gate=torch.zeros_like(active); unsafe=torch.zeros_like(active)
    probes=[]; phases=[]
    mode={30001:'red',30002:'natural',554063:'green',30004:'home_negative'}[seed]
''')
anchor='            if t==0:\n                first_actions='
v=v.replace(anchor,'''            signals=u._stack_pairs.last_pair_rewards
            green_probe=mode=='green'
            obj=u.cube_c if green_probe else u.physical_a
            held_before=u.agent.is_grasping(obj)
            role=u._released_lower.ready
            match=(role if green_probe else ~role)
            legal=signals['stage']==(5 if green_probe else 2)
            trigger=active & match & legal & (probe<0) & ~held_before & (t<280)
            if mode=='natural':
                trigger=torch.zeros_like(trigger)
            if mode=='home_negative':
                trigger=active & (t==0) & ~legal & ~held_before
            probe[trigger]=t
            finger_at_gate |= trigger & u._compute_contact_mask(u.gripper_links,obj)
            q_hold[trigger]=u.agent.robot.get_qpos()[trigger,:7]
            testing=active & (probe>=0) & ((t-probe)<18)
            action[testing,:7]=((q_hold-u._get_arm_target_qpos()[:,:7])/.05).clamp(-1.,1.)[testing]
            action[testing,7]=1
'''+anchor)
v=v.replace("            valid=active & ~was_upper","""            phases.append(rg['stage'].clone())
            held_run=torch.where(testing & u.agent.is_grasping(obj),held_run+1,0)
            success3 |= held_run>=3
            had_contact |= testing & u._compute_contact_mask(u.gripper_links,obj)
            unsafe |= testing & rg['collision']
            valid=active & ~was_upper""")
v=v.replace("    return scene","""    allph=torch.stack(phases)
    scene['closure_probe']=dict(mode=mode,triggers=int((probe>=0).sum()),touch_at_trigger=int(finger_at_gate.sum()),
        eventual_contact=int(had_contact.sum()),held3=int(success3.sum()),held3_clean=int((success3&~unsafe).sum()),
        held3_from_no_contact=int((success3&~finger_at_gate).sum()),interfered=int(unsafe.sum()),
        visits=[int((allph==i).any(0).sum()) for i in range(1,7)],
        first=scene['first_ticks'])
    return scene""")
assert v!=old and 'action[testing,7]=1' in v
s=s.replace(repr(old),repr(v));compile(s,'queue','exec')
(h/'queue_pad_native_ordered.py').write_text(s,'utf8')

