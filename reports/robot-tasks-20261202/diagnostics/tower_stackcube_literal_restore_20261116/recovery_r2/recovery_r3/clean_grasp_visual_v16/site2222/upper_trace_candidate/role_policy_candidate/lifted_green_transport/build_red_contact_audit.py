"""Add passive reward/contact readback to the exact normal 820 fixed-scene replay."""
from pathlib import Path
import ast

here=Path(__file__).resolve().parent
queue=(here/'queue_carry_eval_0820_fixed.py').read_text('utf8')
native=next(n.value.value for n in ast.parse(queue).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='native_code')

def once(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)

new=once(native,'    upper_trace=[]','    upper_trace=[]\n    ledger=[]')
new=once(new,'obs,_,term,trunc,info=env.step(action)','obs,paid,term,trunc,info=env.step(action)')
marker="            metric.observe(u,active)"
observer="""
            if seed==30007:
                pair=u._stack_pairs
                red,blue,green=u.physical_a,u.physical_b,u.cube_c
                target=pair.ca._compute_stack_target_pos()
                red_blue=u.scene.get_pairwise_contact_forces(red,blue).norm(dim=1)
                green_red=u.scene.get_pairwise_contact_forces(green,red).norm(dim=1)
                touch=u._compute_contact_mask(u.gripper_links,u.table_scene.table)
                total=pair.last_pair_rewards
                reconstructed=(total['ab']+total['ca']-2*touch.float())/8
                assert torch.allclose(paid,reconstructed,atol=2e-6)
                err=target-red.pose.p
                assert torch.allclose(err,err.new_tensor([0.,0.,.035]).expand_as(err),atol=2e-6)
                delta=green.pose.p-target
                i=24
                def speed(actor):
                    return (actor.linear_velocity[i].norm().item(),actor.angular_velocity[i].norm().item())
                def tilted(actor):
                    q=actor.pose.q[i]
                    return torch.rad2deg(torch.acos((1-2*q[1:3].square().sum()).clamp(-1,1))).item()
                ledger.append(dict(t=t+1,paid=paid[i].item(),ab=total['ab'][i].item(),ca=total['ca'][i].item(),
                    original_ab=pair.ab._r_v44[i].item(),before_gate_ca=pair.ca._r_v44[i].item(),
                    phase=bool(info['phase_current'][i]),base_geometry=bool(info['ab_current'][i]),
                    ca_pose=bool(info['ca_current'][i]),red_velocity=speed(red),blue_velocity=speed(blue),
                    red_deg=tilted(red),blue_deg=tilted(blue),green_deg=tilted(green),
                    red_blue_N=red_blue[i].item(),green_red_N=green_red[i].item(),table=bool(touch[i]),
                    red_pos=red.pose.p[i].tolist(),blue_pos=blue.pose.p[i].tolist(),green_pos=green.pose.p[i].tolist(),
                    final_target=target[i].tolist(),xy_mm=1000*delta[i,:2].norm().item(),z_mm=1000*delta[i,2].item(),
                    supported=bool(info['phase_current'][i] and red_blue[i]>.05),
                    fingers_red=bool(u._compute_contact_mask(u.gripper_links,red)[i]),
                    fingers_blue=bool(u._compute_contact_mask(u.gripper_links,blue)[i]),
                    fingers_green=bool(u._compute_contact_mask(u.gripper_links,green)[i])))
"""
new=once(new,marker,marker+observer)
marker='    return scene'
verify="""
    if seed==30007:
        prior=Path('/data4/py/eval_tower_green_postlift_0820_fixed_2222_20261126/artifacts')
        official=next(x for x in json.loads((prior/'REPORT.json').read_bytes())['scenes'] if x['seed']==seed)
        assert scene['first_rgb_sha256']==official['first_rgb_sha256'] and scene['first_ticks']==official['first_ticks']
        assert scene['success_flags']==official['success_flags'] and scene['original_episode_end_steps']==official['original_episode_end_steps']
        with np.load(art/scene['upper_trace'],allow_pickle=False) as ours,np.load(prior/official['upper_trace'],allow_pickle=False) as old:
            assert hashlib.sha256((prior/official['upper_trace']).read_bytes()).hexdigest()==official['upper_trace_sha']
            assert np.array_equal(ours['fields'],old['fields'])
            delta=np.amax(np.abs(ours['values'][:,24]-old['values'][:,24]))
            assert delta<3e-5,delta
        (art/'RED_SUPPORT_AUDIT.json').write_text(json.dumps(dict(seed=seed,lane=24,target_trace_max_error=float(delta),
            ticks=scene['first_ticks']['carried_green_lift10'][24],rows=ledger),allow_nan=False))
"""
new=once(new,marker,verify+marker)
compile(new,'reward_contact_observer','exec')
queue=once(queue,'native_code='+repr(native),'native_code='+repr(new))
queue=once(queue,"job='eval_tower_green_postlift_0820_fixed_2222_20261126'","job='eval_tower_green_red_contact_0820_2222_20261127'")
queue=once(queue,"method='Deterministic frozen post-lift reward PPO from HOME, '+group+' scenes, ordered lower-to-upper physical scoring'",
    "method='Read actual red and green reward terms, body velocities and forces in the fixed frozen policy HOME replay'")
compile(queue,'queue_red_contact_audit','exec')
(here/'queue_red_contact_audit.py').write_text(queue,'utf8')
