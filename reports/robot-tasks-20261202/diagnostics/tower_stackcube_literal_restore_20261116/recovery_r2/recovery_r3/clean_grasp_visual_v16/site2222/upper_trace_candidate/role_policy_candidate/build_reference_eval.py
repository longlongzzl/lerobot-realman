"""Bind the strict, zero-update HOME replay and video recorder to the release-role checkpoint."""
from pathlib import Path

here = Path(__file__).resolve().parent
original = (here.parent/'build_stage_eval.py').read_text('utf8')
original = original.replace('site=here.parent', 'site=here.parents[1]')
original = original.replace('supported_upper_trace_s1_2222_20261125_r1', 'released_stack_roles_ref095_s1_2222_20261126_r1')
original = original.replace('supported_upper_trace_checkpoints_2222_20261125', 'released_roles_ref095_checkpoints_2222_20261126')
original = original.replace('eval_tower_stage_%04d_%s_2222_20261125', 'eval_tower_ref_roles_%04d_%s_2222_20261126')
original = original.replace('Tower-qualified-upper-trace', 'Tower-released-StackCube-roles-v1')
original = original.replace('frozen stage-PPO from HOME', 'frozen release-role PPO from HOME')
line = "native=change(native,'and net.uses_phase_handoff','and net.uses_phase_handoff and net.uses_release_history')"
geometry = """            offset=u.cube_c.pose.p-u._stack_pairs.ca._compute_stack_target_pos()
            target_xy=offset[:,:2].norm(dim=1)
            clearance=bottom_clearance(u.cube_c.pose,.015)
            upper_trace.append(torch.stack((active,supported,green,clearance,target_xy,offset[:,2],
                info['ca_current'],ca,info['good_current'],action[:,7],info['ab_current'],
                u._compute_contact_mask(u.gripper_links,u.physical_a),u._compute_contact_mask(u.gripper_links,u.physical_b),
                u._compute_contact_mask(u.gripper_links,u.table_scene.table)),dim=-1).cpu().numpy())
"""
save_geometry = """    path=art/('upper_geometry_%d.npz'%seed)
    np.savez_compressed(path,values=np.stack(upper_trace),fields=['active','supported','grip','clearance','xy','z','top_pose',
        'top_load','good','jaw','base_pose','red_contact','blue_contact','table_contact'])
    scene.update(upper_trace=path.name,upper_trace_sha=hashlib.sha256(path.read_bytes()).hexdigest())
"""
choose_clip = """    geometry=np.stack(upper_trace)
    held=(geometry[:,:,0]>.5)&(geometry[:,:,1]>.5)&(geometry[:,:,2]>.5)
    lifted_at=np.asarray(scene['first_ticks']['carried_green_lift10'])
    held&=(lifted_at[None,:]>0)&(np.arange(1,len(held)+1)[:,None]>=lifted_at[None,:])
    distance=np.hypot(geometry[:,:,4],geometry[:,:,5])
    scene['nearest_held_goal_m']=np.where(held,distance,1.).min(axis=0).tolist()
"""
for before,after in [('    release_trace=[]','    release_trace=[]\n    upper_trace=[]'),
                     ('            for key,threshold in lengths.items():',geometry+'            for key,threshold in lengths.items():'),
                     ('    lane=max(range(32),key=lambda i:rank(scene,i))',choose_clip+'    lane=max(range(32),key=lambda i:rank(scene,i))'),
                     ('lower,red_lift,red_grip,-lane)',"lower,red_lift,red_grip,-scene['nearest_held_goal_m'][lane],-lane)"),
                     ('    return scene',save_geometry+'    return scene')]:
    line += '\nnative=change(native,'+repr(before)+','+repr(after)+')'
marker = 'source=change(source,"native_code=NATIVE_CODE"'
assert original.count(marker) == 1
original = original.replace(marker, line + '\n' + marker)
original = original.replace('queue_stage_eval_', 'queue_reference_eval_').replace("'_stage_eval_", "'_reference_eval_")
exec(compile(original, __file__, 'exec'), {'__file__': __file__, '__name__': '__main__'})
