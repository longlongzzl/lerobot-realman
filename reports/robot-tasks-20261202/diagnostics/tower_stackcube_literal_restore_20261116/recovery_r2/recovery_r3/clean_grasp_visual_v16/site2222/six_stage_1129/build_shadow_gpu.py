import ast,hashlib
from pathlib import Path
h=Path(__file__).resolve().parent
s=(h/'queue_smoke.py').read_text('utf8')
s=s.replace('eval_tower_sixstage_reward_readback_2222_20261129_r3','eval_tower_centered_flight_paired_2222_20261130_r1')
s=s.replace('seeds=fixed[:2]','seeds=fixed')
old=next(x.value.value for x in ast.parse(s).body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','')=='native_code')
n=old
anchor='    green_touched=torch.zeros_like(active)'
block="""
    from literal_two_placements import StackCubeTwoPlacements
    from release_history import ReleaseHistory
    from centered_flight_candidate import StackCubeTwoPlacements as Proposed
    class SceneView:
        def __init__(self,live):
            self.live=live
            self._released_lower=ReleaseHistory(live._elapsed_steps)
            for key in ('last','ready','run'):
                setattr(self._released_lower,key,getattr(live._released_lower,key).clone())
        def __getattr__(self,key):return getattr(self.live,key)
    def tracker(cls):
        scene=SceneView(u)
        strategy=cls(scene)
        for key,value in vars(u._stack_pairs).items():
            if torch.is_tensor(value) and hasattr(strategy,key):setattr(strategy,key,value.clone())
        strategy.last_pair_rewards={key:v.clone() for key,v in u._stack_pairs.last_pair_rewards.items()}
        return scene,strategy
    control_view,control=tracker(StackCubeTwoPlacements)
    proposed_view,proposed=tracker(Proposed)
    pair_ever=torch.zeros((6,32),device=u.device,dtype=torch.bool)
    safe_streak=torch.zeros(32,device=u.device,dtype=torch.long)
"""
assert n.count(anchor)==1
n=n.replace(anchor,anchor+block)
anchor="            charged=active & rg['collision']"
block="""            # The PPO actor sees the original observation. Both reward implementations read this post-physics state.
            reading={k:v for k,v in info.items() if k!='_six_stage_reward'}
            base=control.reward(None,action,dict(reading))
            proposed_before=proposed_view._released_lower.ready.clone()
            change=proposed.reward(None,action,dict(reading))
            assert torch.equal(base[active],reward.paid[active])
            assert torch.equal(control_view._released_lower.ready[active],u._released_lower.ready[active])
            opened=reward.ab._compute_gripper_open_reward()>=.65
            centered=(u.physical_a.pose.p-reward.ab._compute_stack_target_pos())
            supported=u.scene.get_pairwise_contact_forces(u.physical_a,u.physical_b).norm(dim=-1)>.05
            fingers_clear=~torch.stack([u._compute_contact_mask(u.gripper_links,x) for x in (u.physical_a,u.physical_b,u.cube_c)]).any(0)
            arms_clear=~torch.stack([u._compute_contact_mask(reward.arm_links,x) for x in (u.physical_a,u.physical_b,u.cube_c)]).any(0)
            safe=active & info['phase_current'] & opened & ~u.agent.is_grasping(u.physical_a) & supported & fingers_clear & arms_clear & (centered[:,:2].norm(dim=1)<=.020) & (centered[:,2]>=-.004) & (centered[:,2]<=.015)
            safe_streak=torch.where(safe,safe_streak+1,0)
            just_qualified=active & proposed_view._released_lower.ready & ~proposed_before
            assert (safe_streak[just_qualified]>=10).all()
            assert torch.isfinite(change).all()
            assert (change[active & proposed.last_pair_rewards['collision']]<=-2.+1e-6).all()
            pair_ever |= torch.stack([active & control_view._released_lower.ready,active & proposed_view._released_lower.ready,
                                     active & (safe_streak>=10),active & rg['full_ordered'],active & proposed.last_pair_rewards['full_ordered'],
                                     active & proposed.centered_path])
"""
assert n.count(anchor)==1
n=n.replace(anchor,block+anchor)
n=n.replace("    scene['reward_counts']=counts.tolist()", """    assert not (pair_ever[0]&~pair_ever[1]).any()
    scene['paired_release_flags']=dict(zip(('original','proposed','physical_clean10','original_tower','proposed_tower','centered_path'),pair_ever.tolist()))
    scene['reward_counts']=counts.tolist()""")
compile(n,'native','exec')
s=s.replace('native_code='+repr(old),'native_code='+repr(n))
s=s.replace("source=json.loads((D/'row.json').read_bytes())","shadow_file=write('centered_flight_candidate.py',"+repr((h/'centered_flight_candidate.py').read_text('utf8'))+")\nsource=json.loads((D/'row.json').read_bytes())")
s=s.replace("source_files=[D/", "source_files=[shadow_file,D/",1)
s=s.replace('physical contact and immediate debit readback.','score original and proposed release on identical physical steps without changing actor input.')
s=s.replace("if empty and dispatcher.storage_ok() and shutil.disk_usage(W).free>400000000:\n            assert dispatcher.admission(dict(row),1,uuid,int(total),int(free),[])[0]","if empty and dispatcher.storage_ok() and shutil.disk_usage(W).free>400000000 and dispatcher.admission(dict(row),1,uuid,int(total),int(free),[])[0]:")
compile(s,'shadow_queue','exec')
(h/'queue_paired_flight.py').write_text(s,'utf8')

