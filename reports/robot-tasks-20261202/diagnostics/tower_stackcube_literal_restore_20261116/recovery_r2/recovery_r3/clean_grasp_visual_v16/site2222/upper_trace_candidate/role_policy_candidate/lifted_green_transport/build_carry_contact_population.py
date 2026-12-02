"""Record component payments and physical motion in a normal HOME evaluation."""
import ast
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
it=int(sys.argv[1])
queue=(here/('queue_carry_eval_%04d_fixed.py'%it)).read_text('utf8')
native=next(n.value.value for n in ast.parse(queue).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='native_code')
def change(source,a,b):
    assert source.count(a)==1,a
    return source.replace(a,b)
new=change(native,'    upper_trace=[]','    upper_trace=[]\n    contact_ledger=[]')
new=change(new,'obs,_,term,trunc,info=env.step(action)',
           "upper_role_before=obs['state'][:,22].detach().clone()\n            obs,paid,term,trunc,info=env.step(action)")
start='            metric.observe(u,active)'
observer="""
            p=u._stack_pairs
            red,blue,green=u.physical_a,u.physical_b,u.cube_c
            rt=u._compute_contact_mask(u.gripper_links,u.table_scene.table)
            payments=p.last_pair_rewards
            assert torch.allclose(paid,(payments['ab']+payments['ca']-2*rt.float())/8,atol=2e-6)
            up_red=1-2*red.pose.q[:,1:3].square().sum(1)
            up_blue=1-2*blue.pose.q[:,1:3].square().sum(1)
            contact_ledger.append(torch.cat([red.pose.p,blue.pose.p,green.pose.p,p.ca._compute_stack_target_pos(),
                torch.stack([paid,payments['ab'],payments['ca'],u.scene.get_pairwise_contact_forces(green,red).norm(dim=1),
                u.scene.get_pairwise_contact_forces(red,blue).norm(dim=1),red.linear_velocity.norm(dim=1),
                red.angular_velocity.norm(dim=1),up_red,up_blue,upper_role_before,info['phase_current']],dim=1)],dim=1).cpu().numpy().copy())
"""
new=change(new,start,start+observer)
start='    return scene'
new=change(new,start,"""    ledger_path=art/('contact_payments_%d.npz'%seed)
    cols=['red_x','red_y','red_z','blue_x','blue_y','blue_z','green_x','green_y','green_z','goal_x','goal_y','goal_z',
          'paid','lower_reward','upper_reward','green_red_N','red_blue_N','red_speed','red_spin','red_up_z','blue_up_z',
          'upper_role_before','lower_phase_after']
    np.savez_compressed(ledger_path,values=np.stack(contact_ledger),fields=cols)
    scene.update(contact_ledger=ledger_path.name,contact_ledger_sha=hashlib.sha256(ledger_path.read_bytes()).hexdigest())
"""+start)
compile(new,'contact_payment_ledger','exec')
queue=change(queue,'native_code='+repr(native),'native_code='+repr(new))
queue=change(queue," scenes, ordered lower-to-upper physical scoring'"," scenes, ordered lower-to-upper physical scoring with passive contact and payment readback'")
compile(queue,'queue_carry_contact_population','exec')
(here/('queue_carry_contacts_%04d.py'%it)).write_text(queue,'utf8')
if it!=984:
    base=(here/'score_contact_population_0984.py').read_text('utf8')
    score=change(base,'postlift_0984_fixed','postlift_%04d_fixed'%it)
    compile(score,'score_contact_population','exec')
    (here/('score_contact_population_%04d.py'%it)).write_text(score,'utf8')
