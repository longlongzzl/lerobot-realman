from pathlib import Path
h=Path(__file__).resolve().parent;d=h/'carry_pad_target_1201'
src=(d/'check_recorded_transitions.py').read_text('utf8')
t=src[:src.index('    stages=[]')]+"""    samples=[[],[]]
    captures=[set(),set()]
    stacked=[]
"""
t+=src[src.index('    for tick,frame in enumerate(data):'):src.index("        stages.append(reward.last_pair_rewards['stage'])")]
t+='''        fields=reward.last_pair_rewards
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
'''
(d/'check_carry_targets_on_recording.py').write_text(t,'utf8')

