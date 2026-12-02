"""Build a frozen-checkpoint replay with one row per natural HOME episode."""
from pathlib import Path
import ast,base64,zlib,json,sys
d=Path(__file__).resolve().parent
it=int(sys.argv[1])
group=sys.argv[2]
assert group in ('fixed','heldout','baseline_fixed','baseline_heldout') and (it==2441 or 0<it<2441 and it%82==0)
src=(d/'queue_smoke.py').read_text('utf8')
n=next(x.value.value for x in ast.parse(src).body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id',None)=='native_code')
n=n.replace('    green_touched=torch.zeros_like(active)','''    green_touched=torch.zeros_like(active)
    episode_counts = torch.zeros(13,32,device=u.device,dtype=torch.long)
    episode_names=['green_search','finger_hit_before_grip','arm_hit_before_grip','topple_before_grip',
                   'base_unseated_before_grip','green_grasp','green_release','first_green_grip_controls','full_ordered','strict_before_grip','strict_finger_hit','strict_hit_red','strict_hit_blue']
''')
anchor="            green_touched |= was_upper & u.agent.is_grasping(u.cube_c)"
n=n.replace(anchor,'''            # Include the first grasping step so a simultaneous bump cannot look clean.
            seeking = active & was_upper & ~green_touched
            arm_on_stack = (u._compute_contact_mask(reward.arm_links,u.physical_a) |
                            u._compute_contact_mask(reward.arm_links,u.physical_b))
            first_grip=seeking & u.agent.is_grasping(u.cube_c)
            episode_counts += torch.stack([seeking, seeking & wrong_touch, seeking & arm_on_stack,
                seeking & rg['red_toppled'],seeking & ~info['phase_current'],active & was_upper & u.agent.is_grasping(u.cube_c),
                active & was_upper & rg['valid_release'],first_grip,active & rg['full_ordered'],pre,hit,pre & u._compute_contact_mask(u.gripper_links,u.physical_a),pre & u._compute_contact_mask(u.gripper_links,u.physical_b)]).long()
'''+anchor)
assert n.count('episode_counts +=')==1
n=n.replace("    scene['reward_counts']=counts.tolist()","    scene['reward_counts']=counts.tolist()\n    scene['contact_episode_controls']=dict(zip(episode_names,episode_counts.tolist()))")
n=n.replace("with torch.inference_mode():","with torch.no_grad():")
n=n.replace("os._exit(0)","""protocol=json.loads((work/'PROTOCOL.json').read_bytes())
(art/'NATIVE_REPORT.json').write_text(json.dumps(dict(protocol,passed=True,episodes=sum(s['episodes'] for s in report['scenes']),successes=sum(s['success'] for s in report['scenes']))))""")
if not group.startswith('baseline_'):
    from instrument_current_policy import instrument
    n=instrument(n)
compile(n,'native_replay.py','exec')
base='/home/lpy/claude_exp/'
long='ours_tower_six_stage_contact_s1_22_20261130_r1'
job='eval_tower_sixstage_home_%04d_%s_22_20261130'%(it,group)
parent=base+'eval_tower_release_replay_v19_2441_22_20261122'
queue='/home/lpy/claude_exp_queue_20261027/claude_queue'
standard=(d/'../../transport_research_20261122/queue_release_replay_v19_2441_22.py').read_text('utf8')
standard=standard[standard.index("from pathlib import Path"):]
code=(d/'contact_replay_stage22.txt').read_text('utf8')
body="from pathlib import Path\nimport json,hashlib,sys,os,subprocess\n"+("D=Path(%r);W=Path(%r);Q=Path(%r);P=Path(%r);IT=%r;group=%r;job=%r\n"%(base+long,base+job,queue,parent,it,group,job))+"native="+repr(n)+"\n"+code+"\nwork=str(W);queue=str(Q);site='22'\n"+standard
compile(body,'submit_remote','exec')
wrapper="import subprocess,sys,base64,zlib\nsys.exit(subprocess.run(['/home/lpy/anaconda3/envs/maniskill3/bin/python','-B','-'],input=zlib.decompress(base64.b64decode("+repr(base64.b64encode(zlib.compress(body.encode())))+"))).returncode)\n"
(d/('eval22_%04d_%s.py'%(it,group))).write_text(wrapper,'utf8')

