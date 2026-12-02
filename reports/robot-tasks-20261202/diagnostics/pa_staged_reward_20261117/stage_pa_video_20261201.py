from pathlib import Path
import json,shutil,hashlib,fcntl,sys
base=Path('/home/lpy/claude_exp');old=base/'pa_closed20_mixed_video_20261130_r1';w=base/'pa_closed20_mixed_video_20261201_r1'
w.mkdir();(w/'artifacts').mkdir();(w/'tmp').mkdir()
for p in old.glob('*.py'):shutil.copy2(p,w/p.name)
(w/'runtime').symlink_to(old/'runtime',target_is_directory=True)
shutil.copy2(old/'CONTRACT.json',w/'CONTRACT.json');shutil.copy2(base/'pa_video_source_20261201.pt',w/'source.pt')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(w/'source.pt')=='5a9ac11ceadb7194883ce82612669d59c1aed702b4b84458f80488ffdd350aec'
p=w/'train.py';s=p.read_text()
key=" lanes,_=classify_rollout(attempt_observation_frames);budget.flush()"
assert s.count(key)==1
s=s.replace(key,key+"\n torch.save(torch.stack(attempt_observation_frames),W/'physical_frames.pt')\n save('LANES.json',dict(lanes=lanes))")
compile(s,'train.py','exec');p.write_text(s)
b=json.loads((old/'BUDGET.json').read_text())
for k in b:
 if k.endswith(('_attempted','_completed')):b[k]=0
(w/'BUDGET.json').write_text(json.dumps(b))
pins=json.loads((old/'INPUT_PINS.json').read_text())
for name in list(pins):
 if name=='INPUT_PINS.json':del pins[name]
 else:pins[name]=sha(w/name)
(w/'INPUT_PINS.json').write_text(json.dumps(pins));pins['INPUT_PINS.json']=sha(w/'INPUT_PINS.json')
q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue');sys.path.insert(0,str(q));import unified_dispatcher as d
with (q/'queue.lock').open('a') as f:
 fcntl.flock(f,fcntl.LOCK_EX);rows=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()));prev=next(x for x in rows if x['id']==old.name)
 keys=('host','priority','priority_tier_requested','measured_peak_mib','peak_mib','kind')
 j={k:prev[k] for k in keys}
 j.update(id=w.name,status='queued',dependencies=[],preferred_gpu=1,command=[prev['command'][0],'-Bu',str(w/'train.py')],workdir=str(w),artifact_path=str(w),log=str(w/'run.log'),supervisor_log=str(w/'guard.log'),max_runtime_seconds=1800,guard_retry=False,automatic_retry=False,no_automatic_retry=True,resume_checkpoint=str(w/'NO_REPLAY'),env={k:v.replace(str(old),str(w)) for k,v in prev['env'].items()},transfer_manifest=pins,authorization=dict(authorized=True,reason='User requested current evaluation video; same training view and mixed starts'))
 assert d.verified(j) and all(x['id']!=w.name for x in rows)
 rows.append(j);d.save_queue(rows)
print(json.dumps(dict(id=w.name,status=j['status'],checkpoint_steps=8437760)))

