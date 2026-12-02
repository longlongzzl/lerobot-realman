import json,time
from pathlib import Path
root=Path('/home/lpy/claude_exp/ours_tower_carry_pad_target_s1_22_20261201_r1')
n=root/'artifacts/native'
s=Path('/home/lpy/claude_exp_queue_20261027/claude_queue/queue.jsonl')
def last(p):
    if not p.is_file():return {}
    with p.open('rb') as f:
        f.seek(max(0,p.stat().st_size-64000))
        for line in reversed(f.read().splitlines()):
            try:return json.loads(line)
            except ValueError:pass
    return {}
def state():
    ev=sorted(n.glob('evaluation_*.json'))
    if ev:
        try:
            res=json.loads(ev[-1].read_bytes())
            if res.get('reward_version')=='tower_six_stage_carry_pad_target_v4':return res
        except ValueError:pass
    return {}
start=time.monotonic()
while True:
    row=next(x for x in map(json.loads,s.read_bytes().splitlines()) if x['id']==root.name)
    e=state()
    if e or row['status']!='running' or time.monotonic()-start>=48:break
    time.sleep(3)
h=last(n/'health.jsonl')
x=last(n/'SIX_STAGE_EXPOSURE.jsonl')
out=dict(status=row['status'],gpu=row.get('gpu'),steps=h.get('model_step'),adam=h.get('Adam_returned'),stage=x)
if e:
    assert e['episodes']==256
    scenes=e['scenes']; q=[v['physical_quality'] for v in scenes]
    red1=sum(a[0] for v in q for a in v['held1cm_ever_flags'])
    redmax=max(a[0] for v in q for a in v['max_held_bottom_clearance_m'])
    green1=sum(a[1] for v in q for a in v['held1cm_ever_flags'])
    out['eval']=dict(iteration=e['iteration'],steps=e['training_model_step'],adam=e['optimizer_steps'],episodes=e['episodes'],success=e['success'],q=e['physical_quality_counts'],placements=e['placement_counts'],red_above1cm=red1,green_above1cm=green1,max_red_held_z_mm=1000*redmax)
else:
    with (root/'artifacts/native.log').open('rb') as f:
        f.seek(max(0,(root/'artifacts/native.log').stat().st_size-1200))
        out['tail']=f.read().decode(errors='replace')[-280:]
print(json.dumps(out))
