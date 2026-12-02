from pathlib import Path
h=Path(__file__).resolve().parent;w=h/'carry_pad_target_1201';p=w/'verify_six_stage.py';s=p.read_text('utf8')
key="    # Move only the hand to its waypoint."
rotate="""    # A 90 degree wrist yaw about the cube rotates the measured grasp offset.
    links=(u.agent.finger1_link,u.agent.finger2_link)
    original_poses=[link.pose for link in links]
    for link in links:
        raw=link.pose.raw_pose.clone()
        delta=raw[:,:3]-red.pose.p
        raw[:,:3]=red.pose.p+torch.stack((-delta[:,1],delta[:,0],delta[:,2]),dim=-1)
        wq,xq,yq,zq=raw[:,3:].clone().unbind(-1)
        raw[:,3:]=torch.stack((wq-zq,xq-yq,xq+yq,wq+zq),dim=-1)*(.5**.5)
        link.pose=NS(raw_pose=raw)
    step()
    turned=torch.stack((-actual_offset[:,1],actual_offset[:,0],actual_offset[:,2]),dim=-1)
    assert torch.allclose(pair.last_pair_rewards['placement_pad_target']-target,turned,atol=1e-6)
    for link,pose in zip(links,original_poses):link.pose=pose
    step()
    signals=pair.last_pair_rewards
"""
assert key in s;s=s.replace(key,rotate+key)
a="""    held[id(green)][:4]=False;jaw[:4,7]=0
    step()
    assert u._stack_pairs.last_pair_rewards['valid_release'][:4].tolist()==[True,False,False,True]"""
b="""    held[id(green)][:4]=False;jaw[:4,7]=0
    # Losing physical red/blue support during the drop cancels its history.
    forces(red,blue)[3,2]=0
    step()
    assert u._stack_pairs.last_pair_rewards['valid_release'][:4].tolist()==[True,False,False,False]
    forces(red,blue)[3,2]=1"""
assert a in s;s=s.replace(a,b).replace('    assert u._stack_pairs.paid[0]==0','    assert not u._stack_pairs.finished[3]\n    assert u._stack_pairs.paid[0]==0').replace('off_center_compensation=True,','off_center_compensation=True,wrist_turn=True,lost_support_cancels_release=True,')
p.write_text(s,'utf8')
st=(h/'make_ordered_pad_stage.py').read_text('utf8').replace("w=h/'pad_alignment_1201'","w=h/'carry_pad_target_1201'").replace('tower_pad_closure_s1_2222_20261201_r3','tower_carry_pad_target_s1_2222_20261201_r1').replace('tower_six_stage_pad_closure_v3','tower_six_stage_carry_pad_target_v4').replace('Tower-six-stage-pad-closure-v3','Tower-six-stage-carry-pad-target-v4').replace('Opposed finger closure geometry and supported release handoff with selective PPO bootstrap.','Grasp-relative transport target, physical block alignment and ordered supported releases.').replace("h/'stage_pad_closure_ordered.py'","h/'stage_carry_pad_target.py'")
(h/'make_carry_pad_target_stage.py').write_text(st,'utf8')

