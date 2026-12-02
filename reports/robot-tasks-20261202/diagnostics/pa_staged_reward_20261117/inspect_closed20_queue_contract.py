from pathlib import Path
import sys,json,inspect
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue');sys.path.insert(0,str(q));import unified_dispatcher as d
print(inspect.getsource(d.verified)[:1800]);print(inspect.getsource(d.admission)[:2600])
r=next(j for j in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if j['id']=='pa_lift_credit_s1_long_7009_20261119_r1')
print({k:v for k,v in r.items() if k in ('priority','priority_tier_requested','task','method','output_ceiling_bytes','no_automatic_retry','guard_mib','allowed_gpus','registered_peak_mib','peak_mib','measured_peak_mib','max_runtime_seconds')})
w=Path(r['workdir']).parent/'pa_home_splitclip_20261101';print([(s,(w/s).exists()) for s in ['cache','pick_anything_v11_contact_approach_20261018','std_camera_dr_v1.json']])

