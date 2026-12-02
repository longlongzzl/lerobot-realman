import json,statistics,hashlib
from pathlib import Path
W=Path('/data-training/zz/claude_robot_rl/out/pa_retry_paired_20261127_r1')
A=lambda m:W/m/'artifacts'
read=lambda p:json.loads(p.read_text())
def empty(lane):
 return bool(lane['attempts'] and lane['attempts'][0]['failure']=='empty_close')
def by_key(e):
 return {(x['seed'],x['tile'],x['model_id']):x for x in e['lanes']}
def count(e,keys):
 x=[by_key(e)[k] for k in keys]
 return dict(n=len(x),empty=sum(map(empty,x)),reopen=sum(v['reopened_after_failure'] for v in x),reclose=sum(v['reclosed_after_failure'] for v in x),regrasp=sum(v['regrasped_after_failure'] for v in x),grasp=sum(v['ever_grasp'] for v in x),lift=sum(v['ever_lift'] for v in x))
def summarize(e):
 l=[x for x in e['lanes'] if empty(x)]
 m=e['after_empty']
 return dict(stats=e['stats'],after_confirmed_empty=dict(cases=len(l),reopened=sum(x['reopened_after_failure'] for x in l),reclosed=sum(x['reclosed_after_failure'] for x in l),median={k:statistics.median(x[k] for x in m) if m else None for k in ['target_fraction','min_command_fraction','max_jaw_reopening','std']}))
d={m:[read(A(m)/('eval_%05d.json'%i)) for i in (0,4)] for m in ('control','repair')}
b0,c=d['control'];b1,r=d['repair']
keys=set(by_key(b0));assert len(keys)==64 and all(set(by_key(e))==keys for e in [b1,c,r])
s0=read(A('control')/'SOURCE.json');assert s0==read(A('repair')/'SOURCE.json')
same={k for k in keys if empty(by_key(c)[k]) and empty(by_key(r)[k])}
wins=lambda e:{k for k,l in by_key(e).items() if l['ever_grasp']}
print(json.dumps(dict(parent=s0,initial_exact=b0['lanes']==b1['lanes'],initial=[summarize(b0),summarize(b1)],control=summarize(c),repair=summarize(r),paired_common_empty={m:count(e,same) for m,e in [('control',c),('repair',r)]},grasp_gained=[list(k) for k in wins(r)-wins(c)],grasp_lost=[list(k) for k in wins(c)-wins(r)],logs={m:[{k:x[k] for k in ['iteration','retry_samples','actor_updates','roi_updates','post_KL']} for x in map(json.loads,(A(m)/'health.jsonl').read_bytes().splitlines())] for m in d},repair_checkpoint=str(A('repair')/'latest.pt'))))
