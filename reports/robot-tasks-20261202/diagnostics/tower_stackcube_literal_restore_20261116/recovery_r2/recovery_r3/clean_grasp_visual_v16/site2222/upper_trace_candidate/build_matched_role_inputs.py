"""Separate visual object roles from the existing actor phase input after a measured lower placement."""
import ast
from pathlib import Path

here=Path(__file__).resolve().parent
job='diag_tower_stage_matched_role_inputs_1640_2222_20261126'
queue=(here/'queue_sampled_credit_1640.py').read_text('utf8')
files=next(n.value for n in ast.parse(queue).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='files')
old=next(ast.literal_eval(v) for k,v in zip(files.keys,files.values) if k.value=='long_entry.py')
roles=(here.parents[1]/'transport_research_20261122/tower_upper_same_actor.py').read_text('utf8')
fn=roles[roles.index('def role_view('):roles.index('seeds(1)\nenv=')]

def once(s,before,after):
    assert s.count(before)==1,before[:100]
    return s.replace(before,after)

new=once(old,'def test_donor_handoff(',fn+'\ndef test_donor_handoff(')
a=new.index("    repeat=spec['modes']")
b=new.index('    home=[',a)
new=new[:a]+"""    assert mode in ('new_upper','lower_phase','roles','roles_lower_phase')
    head=recipient.feature_net.extractors['rgb_0'].roi_predictor
    ys=torch.arange(128,device=u.device).view(1,1,128,1)
    xs=torch.arange(128,device=u.device).view(1,1,1,128)
    changes=[]
"""+new[b:]
a=new.index('            if repeat>=0:')
b=new.index('            action=torch.where',a)
new=new[:a]+"""            altered=input_obs
            phase=info['full_private_state']
            original=b
            pixels=torch.zeros((n,3),device=u.device)
            if mode!='new_upper' and after.any():
                if mode in ('roles','roles_lower_phase'):
                    rgb,pixels=role_view(input_obs['rgb_0'],head,after,ys,xs)
                    altered=dict(rgb_0=rgb,state=input_obs['state'])
                if mode in ('lower_phase','roles_lower_phase'):
                    phase=phase.clone()
                    phase[after,28]=0
                b=recipient.get_action(altered,phase,deterministic=True,alpha=0)
            changes.append(torch.stack([after,info['full_private_state'][:,28],phase[:,28],
                                        *pixels.unbind(1),original[:,7],b[:,7],(b[:,:7]-original[:,:7]).norm(dim=1)],dim=1).cpu().numpy())
"""+new[b:]
new=once(new,'    rows=[]',"""    audit=art/('role_inputs_%s_%d.npz'%(mode,seed))
    np.savez_compressed(audit,values=np.stack(changes),fields=['after','phase_orig','phase_used','red_px','blue_px','green_px','jaw_before','jaw_after','arm_delta'])
    rows=[]""")
new=once(new,'return dict(trace=trace_file.name,','return dict(role_trace=audit.name,role_sha=hashlib.sha256(audit.read_bytes()).hexdigest(),trace=trace_file.name,')
compile(new,'role_input_factorial','exec')
queue=once(queue,repr(old),repr(new))
queue=once(queue,"JOB='diag_tower_stage_sampled_credit_1640_2222_20261126'","JOB="+repr(job))
queue=once(queue,"recipe.update(modes=['new_upper','sample_0','sample_1','sample_2'])","recipe.update(modes=['new_upper','lower_phase','roles','roles_lower_phase'])")
queue=once(queue,'Frozen upper actor mean and native Normal rollouts with observed rewards and critic values after a matched lower handoff',
           'Compare native green roles, lower phase input, target-role camera channels, and their combination from 37 reproducible lower placements with the same frozen actor.')
queue=once(queue,'seed=30003,deterministic=False,training_job=False','seed=30003,deterministic=True,training_job=False')
compile(queue,'queue_role_inputs','exec')
(here/'queue_matched_role_inputs.py').write_text(queue,'utf8')
