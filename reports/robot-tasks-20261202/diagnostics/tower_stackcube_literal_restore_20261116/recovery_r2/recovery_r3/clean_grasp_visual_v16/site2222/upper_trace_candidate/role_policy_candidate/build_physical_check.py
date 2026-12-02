"""Use the exact trainable stateless actor wrapper, from true HOME before the first physical contact."""
import ast
from pathlib import Path
import json
import hashlib

here=Path(__file__).resolve().parent
parent=here.parent
src=(parent/'queue_full_home_roles.py').read_text('utf8')
proof=json.loads((here/'native_cpu_check.result.json').read_bytes())
assert proof['rc']==0 and proof['data']['raw_critic_aux_and_roi_match'] and proof['data']['checks'][-1]['modified_pixels']>0
job='diag_tower_stateless_role_policy_1640_2222_20261126'
def once(s,a,b):
    assert s.count(a)==1,a[:150]
    return s.replace(a,b)
files=next(n.value for n in ast.parse(src).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='files')
old=next(ast.literal_eval(v) for k,v in zip(files.keys,files.values) if k.value=='long_entry.py')
s=once(old,'from model_runtime import load_model_source, tensor_digest','from model_runtime import load_model_source, tensor_digest\nfrom actor_target_roles import with_target_roles')
a=s.index('def role_view(')
b=s.index('def test_donor_handoff(',a)
s=s[:a]+s[b:]
a=s.index("    assert mode in ('new_upper'")
b=s.index('    geometry=[]',a)
s=s[:a]+"""    assert mode in ('new_upper','stateless_roles')
    changes=[]
"""+s[b:]
s=once(s,'            assert donor is recipient\n            b=a',"""            phase_now=info['full_private_state'][:,28]>.5
            b=recipient.get_action(input_obs,info['full_private_state'],deterministic=True,alpha=0) if mode=='stateless_roles' and phase_now.any() else a
            assert torch.allclose(a[~phase_now],b[~phase_now],rtol=1e-5,atol=5e-6)""")
a=s.index('            altered=input_obs');b=s.index('            if idx%4',a)
s=s[:a]+"""            selected=phase_now & (mode=='stateless_roles')
            changes.append(torch.stack([after,phase_now,selected,a[:,7],b[:,7],(a[:,:7]-b[:,:7]).norm(dim=1)],dim=1).cpu().numpy())
            action=b
"""+s[b:]
s=once(s,"fields=['after','phase_orig','phase_used','red_px','blue_px','green_px','jaw_before','jaw_after','arm_delta']",
         "fields=['after','phase_orig','select_roles','jaw_before','jaw_after','arm_delta']")
s=once(s,"u._compute_contact_mask(u.gripper_links,u.physical_b)],dim=1)",
       "u._compute_contact_mask(u.gripper_links,u.physical_b),u.agent.is_grasping(u.physical_a)&~table,bottom_clearance(u.physical_a.pose,.02)],dim=1)")
s=once(s,"'finger_red','finger_blue'])","'finger_red','finger_blue','red_clean','red_bottom'])")
a=s.index('    donor=net');b=s.index('    report=dict',a)
s=s[:a]+"""    donor=net
    cls=with_target_roles(load_model_source().Agent)
    wrapped=cls('softmax',.2,env,{k:obs[k] for k in ('rgb_0','state')},'4',10,5,
        env.unwrapped.device,0,30,1,1,critic_use_pi=1,roi_keys=('gripper','cube_a','cube_b','cube_c')).to(env.unwrapped.device)
    wrapped.load_state_dict(net.state_dict(),strict=True)
    wrapped.eval()
    assert tensor_digest(wrapped.state_dict())==spec['model_digest']
"""+s[b:]
s=once(s,'scene=test_donor_handoff(env,donor,net,seed,mode)','scene=test_donor_handoff(env,donor,wrapped,seed,mode)')
s=once(s,"    assert tensor_digest(donor.state_dict())==spec['donor_model']","    assert tensor_digest(donor.state_dict())==tensor_digest(wrapped.state_dict())==spec['donor_model']")
compile(s,'stateless_role_sim','exec')
src=once(src,repr(old),repr(s))
src=once(src,"JOB='diag_tower_own_home_roles_1640_2222_20261126'","JOB="+repr(job))
src=once(src,"modes=['new_upper','roles_lower_phase']","modes=['new_upper','stateless_roles']")
a=src.index("method='Single frozen");b=src.index('deterministic=True',a)
src=src[:a]+"""method='Frozen candidate policy from HOME using its native phase bit and the deployed probability path on all 300 steps. Paired with unmodified native means on each of four original comparison scenes.',seed=839117,"""+src[b:]
module=(here/'actor_target_roles.py').read_bytes()
src=once(src,'files.update({\'recipe.json\'',"""verified_module=Path('/data4/py/diag_tower_verify_target_roles_1640_2222_20261126/actor_target_roles.py')
assert sha(verified_module)==%r
files['actor_target_roles.py']=verified_module.read_text()
files.update({'recipe.json'"""%hashlib.sha256(module).hexdigest())
compile(src,'queue_verified_stateless','exec')
(here/'queue_physical_check.py').write_text(src,'utf8')
