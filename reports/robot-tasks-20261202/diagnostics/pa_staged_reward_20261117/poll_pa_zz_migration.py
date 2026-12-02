from pathlib import Path
import json,subprocess,statistics
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16');w=q.parent/'pa_closed20_du_resume_20261201_r1';a=w/'artifacts';read=lambda p:json.loads(p.read_bytes())
j=next(x for x in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if x['id']==w.name)
d=dict(status=j['status'],reason=j.get('reason'),steps=read(w/'BUDGET.json')['training_completed'])
for name in ['FAILURE.json','RESUMED.json','RESET.json']:
 if (a/name).exists():d[name]=read(a/name) if name!='RESET.json' else {k:read(a/name)[k] for k in ['training_scenes','closed_total','closed_lanes']}
h=list(map(json.loads,(a/'health.jsonl').read_bytes().splitlines()))
old=[x for x in h if x['iteration']<=944][-20:];new=[x for x in h if x['iteration']>944]
d['before_seconds']=statistics.mean(x['seconds'] for x in old);d['new']=[dict(iteration=x['iteration'],seconds=x['seconds'],updates=x['actor_updates']) for x in new[-6:]]
if (w/'train.log').exists() and ('FAILURE.json' in d or not d['new']):d['tail']=(w/'train.log').read_bytes()[-800:].decode(errors='replace')
d['gpu_apps']=subprocess.getoutput('nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader').splitlines()
print(json.dumps(d))

