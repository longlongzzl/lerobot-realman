"""Evaluate the same native actor through both placements from HOME on four new fixed seeds."""
import ast
from pathlib import Path

here=Path(__file__).resolve().parent
source=(here/'queue_matched_role_inputs.py').read_text('utf8')
oldjob='diag_tower_stage_matched_role_inputs_1640_2222_20261126'
job='diag_tower_own_home_roles_1640_2222_20261126'
def once(s,before,after):
    assert s.count(before)==1,before[:150]
    return s.replace(before,after)
files=next(n.value for n in ast.parse(source).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='files')
old=next(ast.literal_eval(v) for k,v in zip(files.keys,files.values) if k.value=='long_entry.py')
a=old.index('    donor=load_model_source().Agent')
b=old.index('    report=dict',a)
body=old[:a]+"""    donor=net
    assert spec['donor_model']==spec['model_digest'] and spec['donor_checkpoint']==spec['checkpoint']
"""+old[b:]
body=once(body,"            b=recipient.get_action(input_obs,info['full_private_state'],deterministic=True,alpha=0)","            assert donor is recipient\n            b=a")
body=once(body,"    changes=[]","""    changes=[]
    geometry=[]
    initial_home=(obs['state'][:,:7]-obs['state'][:,8:15]).abs().amax(dim=1)
    assert initial_home.max()<.01""")
body=once(body,"            trace.append(torch.stack(", """            target=u._stack_pairs.ca._compute_stack_target_pos()
            err=u.cube_c.pose.p-target
            table=u._compute_contact_mask(u.gripper_links,u.table_scene.table)
            geometry.append(torch.stack([active,after,supported,clean,bottom_clearance(u.cube_c.pose,.015),
                            err[:,:2].norm(dim=1),err[:,2],info['ca_current'],ca,info['good_current'],
                            info['success'],table,u._compute_contact_mask(u.gripper_links,u.physical_a),
                            u._compute_contact_mask(u.gripper_links,u.physical_b)],dim=1).cpu().numpy())
            trace.append(torch.stack(""")
body=once(body,"    rows=[]","""    physics=art/('geometry_%s_%d.npz'%(mode,seed))
    np.savez_compressed(physics,values=np.stack(geometry),fields=['active','after','supported','clean_green',
        'green_bottom','target_xy','target_z','top_pose','top_load','good','success','finger_table','finger_red','finger_blue'])
    rows=[]""")
body=once(body,"return dict(role_trace=audit.name,","return dict(geometry=physics.name,geometry_sha=hashlib.sha256(physics.read_bytes()).hexdigest(),max_home_error=float(initial_home.max()),role_trace=audit.name,")
body=once(body,"bool(first['lift10'][i]),bool(first['grip3'][i])","bool(first['full20'][i]),bool(first['top'][i]),bool(first['lift10'][i]),bool(first['grip3'][i])")
compile(body,'full_home_single_model','exec')
source=once(source,repr(old),repr(body))
source=once(source,'JOB='+repr(oldjob),'JOB='+repr(job))
a=source.index('recipe.update(modes=')
b=source.index('spec={',a)
source=source[:a]+"""donor=cp
recipe.update(donor_checkpoint=str(cp),donor_sha=sha(cp),donor_model=ev['model_digest'],
              seeds=[839117,593471,713923,427661],modes=['new_upper','roles_lower_phase'])
assert not set(recipe['seeds'])&set(src['evaluation_seeds'])
assert not set(recipe['seeds'])&{30003,47281,554063,408791,729134,612047,315914,845162,943281,253709}
"""+source[b:]
a=source.index("method='Compare native green roles")
b=source.index('deterministic=True',a)
source=source[:a]+"""method='Single frozen 20M Tower actor from HOME, original input versus upper role remapping and lower phase after the first stable supported placement, on four new scene seeds',seed=839117,"""+source[b:]
compile(source,'queue_own_home_roles','exec')
(here/'queue_full_home_roles.py').write_text(source,'utf8')
