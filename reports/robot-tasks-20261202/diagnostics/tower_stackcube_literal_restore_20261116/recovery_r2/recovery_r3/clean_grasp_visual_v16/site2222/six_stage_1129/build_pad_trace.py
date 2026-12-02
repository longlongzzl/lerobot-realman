import ast
from pathlib import Path
h=Path(__file__).parent
src=(h/'../red_topple_1127/queue_eval_fixed.py').read_text('utf8')
old=next(n.value.value for n in ast.parse(src).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='native_code')
code=old.replace('    contact_ledger=[]','    contact_ledger=[]\n    jaw_trace=[]')
code=code.replace('            up_red=','''            links=[u.agent.finger1_link,u.agent.finger2_link,u.agent.finger1_pad,u.agent.finger2_pad,u.agent.tcp]
            poses=[link.pose.raw_pose for link in links]+[block.pose.raw_pose for block in (red,blue,green)]
            contacts=torch.stack([u._compute_contact_mask(u.gripper_links,b) for b in (red,blue,green)],1)
            arm_links=[l for l in u.agent.robot.links if l.name not in {f.name for f in u.gripper_links}]
            arm_hit=torch.stack([u._compute_contact_mask(arm_links,b) for b in (red,blue,green)],1).any(1)
            signals=[active,action[:,7],p.ab._compute_gripper_open_reward(),u.agent.is_grasping(red),u.agent.is_grasping(green),
                     contacts[:,0],contacts[:,1],contacts[:,2],rt,arm_hit,info['phase_current'],info['ab_current'],info['ca_current'],info['success'],upper_role_before,
                     u.scene.get_pairwise_contact_forces(red,blue).norm(dim=1),u.scene.get_pairwise_contact_forces(green,red).norm(dim=1),
                     u.scene.get_pairwise_contact_forces(green,blue).norm(dim=1),payments['red_toppled']]
            jaw_trace.append(torch.cat(poses+[torch.stack(signals,1)],1).detach().cpu().numpy())
            up_red=''')
code=code.replace("    q=metric.result()", "    np.savez_compressed(art/('jaw_%d.npz'%seed),values=np.stack(jaw_trace))\n    q=metric.result()")
src=src.replace(repr(old),repr(code)).replace('eval_tower_red_topple_2441_fixed_2222_20261127','eval_tower_pads_trace_2222_20261201_r2').replace("seeds=fixed if group=='fixed' else unseen","seeds=[fixed[0],fixed[1],unseen[0]]")
compile(src,'queue','exec')
(h/'queue_pad_trace.py').write_text(src,'utf8')


