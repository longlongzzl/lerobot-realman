import hashlib
import json
import sys
from pathlib import Path
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
job='ours_tower_red_center_distance_s1_zz_20261202_r1'
w=q.parent/job
def load(p):return json.loads(p.read_bytes())
backup=max(q.glob('zz_pairing_*/queue.jsonl'),key=lambda p:p.stat().st_mtime).parent
old=load(backup/'LONG_SPEC.json')
new=load(w/'LONG_SPEC.json')
cfg=load(q/'config.json');old_cfg=load(backup/'config.json')
sys.path.insert(0,str(q));import unified_dispatcher as d
row=next(r for r in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if r['id']==job)
delta=[k for k in new['payload_pins'] if new['payload_pins'][k]!=old['payload_pins'][k]]
assert set(delta)=={'site_entry.py','tower_io.py'} and new['checkpoint_sha256']==old['checkpoint_sha256']
assert {k for k in cfg if cfg[k]!=old_cfg[k]}=={'max_jobs_per_gpu'} and cfg['max_jobs_per_gpu']==2
assert d.verified(row) and not d.allocator_requires_empty_gpu(row)
states=[]
for idx,u in zip(new['allowed_gpus'],new['allowed_gpu_uuids']):
    residents=d.active_leases(idx,u)
    states.append([idx,len(residents)])
    if len(residents)>=2:
        trial=dict(row)
        free=int(d.command(['nvidia-smi','--id='+u,'--query-gpu=memory.free','--format=csv,noheader,nounits']))
        ok,e=d.admission(trial,idx,u,81920,free,residents)
        assert not ok, (idx,e)
print(json.dumps(dict(cap=cfg['max_jobs_per_gpu'],job=job,cap_was=old_cfg['max_jobs_per_gpu'],status=row['status'],
    manifest_passed=True,changed_payloads=delta,reward_unchanged=True,initializer_unchanged=True,project_residents=states,
    reward=new['reward_version'],launch=load(q/(job+'.launch.json'))['a6_card_class'] if (q/(job+'.launch.json')).exists() else None)))
