from pathlib import Path
import json,fcntl,shutil,sys,hashlib,time
b=Path('/home/lpy/claude_exp');q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
old=b/'pa_closed20_mixed_video_20261130_r1';w=b/'pa_cp2262_pickhome_scratch_20261201_r1'
w.mkdir();(w/'tmp').mkdir();(w/'artifacts').mkdir();(w/'runtime').symlink_to(old/'runtime',target_is_directory=True)
for p in old.glob('*.py'):shutil.copy2(p,w/p.name)
for name,source in files.items():(w/name).write_text(source)
c=json.loads((w/'CONTRACT.json').read_text());c['eval_rounds']=[1]+c['eval_rounds'];(w/'CONTRACT.json').write_text(json.dumps(c))
budget=json.loads((w/'BUDGET.json').read_text());budget['evaluation_cap']+=20480;budget['physical_cap']+=20480;(w/'BUDGET.json').write_text(json.dumps(budget))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pins={name:sha(w/name) for name in json.loads((old/'INPUT_PINS.json').read_text()) if name not in ('INPUT_PINS.json','source.pt','ENV.json')}
pins.update({name:sha(w/name) for name in files if name!='BUDGET.json'})
(w/'INPUT_PINS.json').write_text(json.dumps(pins));pins['INPUT_PINS.json']=sha(w/'INPUT_PINS.json')
sys.path.insert(0,str(q));import unified_dispatcher as d
with (q/'queue.lock').open('a') as l:
 fcntl.flock(l,fcntl.LOCK_EX);rows=list(map(json.loads,(q/'queue.jsonl').read_text().splitlines()))
 prev=next(x for x in rows if x['id']==old.name)
 j={k:prev[k] for k in ('host','priority','priority_tier_requested','measured_peak_mib','peak_mib')}
 j.update(id=w.name,status='queued',task='PA CP2262 acquisition plus Pick physical HOME scratch',method='single_visual_PPO',kind='authorized-ours-PPO-fullstate',dependencies=[],preferred_gpu=1,allowed_gpus=[1],require_empty_gpu=True,workdir=str(w),artifact_path=str(w),command=[prev['command'][0],'-Bu',str(w/'train.py')],env={k:v.replace(str(old),str(w)).replace(old.name,w.name) for k,v in prev['env'].items()},log=str(w/'train.log'),supervisor_log=str(w/'guard.log'),max_runtime_seconds=45*86400,training_budget=c['training_steps'],evaluation_budget=budget['evaluation_cap'],guard_retry=False,automatic_retry=False,auto_extend=False,resume_checkpoint=str(w/'artifacts/latest.pt'),transfer_manifest=pins,authorization=dict(authorized=True,reason='User requested fresh PA PPO combining CP2262 and current Pick HOME reward'))
 assert d.verified(j) and all(x['id']!=w.name for x in rows)
 rows.append(j);d.save_queue(rows)
print(json.dumps(dict(id=w.name,status=j['status'],gpu=1,steps=c['training_steps'],eval=c['eval_rounds'][:3])))

