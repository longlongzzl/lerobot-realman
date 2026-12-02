from pathlib import Path
import base64
o='pa_cp3062_approach_probe_22_20261126_r1'
n='pa_cp3062_tcp_measure_22_20261126_r1'
s=Path('approach_probe.py').read_text().replace('position=array(pos),q=array(q),goal=array(goal))','position=array(pos),q=array(q),goal=array(goal),tcp=array(env.agent.tcp_pos),jaw=array(env.agent.controller.controllers["gripper"].qpos))')
s=s.replace('if t%8==0:', 'if t in (0,):')
s=s.replace("        np.savez_compressed", """        for i,lane in enumerate(result):
            diff=R['tcp'][:,i]-R['position'][:,i]
            tcp_dist=np.linalg.norm(R['goal'][:,i]-R['tcp'][:,i],axis=1)
            dist=R['distance'][:,i]
            t=int(dist.argmin())
            tv=int(tcp_dist.argmin())
            lane['tcp_check']=dict(min_tcp_cm=float(100*tcp_dist[tv]),min_tcp_tick=tv,
                finger_cm_at_min_tcp=float(100*dist[tv]),tcp_cm_at_min_finger=float(100*tcp_dist[t]),
                max_gap_mm=float(np.linalg.norm(diff,axis=1).max()*1000),
                median_gap_mm=float(np.median(np.linalg.norm(diff,axis=1))*1000),
                mean_offset_at_stall_mm=(1000*diff[80:160].mean(0)).tolist(),
                max_distance_reward_delta=float(np.max(np.abs(np.tanh(5*dist)-np.tanh(5*tcp_dist)))))
        np.savez_compressed""")
s0=Path('roi_stage_template.py').read_text().replace('pa_cp3062_roi_diagnostic_22_20261126_r2',n).replace('15360','5120').replace("modes=['original','fixed_center','true_box']","modes=['true_box']").replace('__PAYLOAD__',base64.b64encode(s.encode('ascii')).decode('ascii'))
Path('stage_tcp_measure.py').write_text(s0,encoding='ascii')
for a,b in [('register_approach_probe.py','register_tcp_measure.py'),('poll_approach_probe.py','poll_tcp_measure.py')]:
 Path(b).write_text(Path(a).read_text().replace(o,n).replace('true box with offline masked RGB action probes','true box with TCP and physical grasp midpoint measurements'),encoding='ascii')
