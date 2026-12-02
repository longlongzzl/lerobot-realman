from pathlib import Path
import json,os,sys,hashlib,subprocess,shutil,fcntl
b=Path('/data-training/zz/claude_robot_rl');q=b/'out/dispatcher_ops16';old=q.parent/'pa_closed20_migrated_zz_20261130_r1';w=q.parent/'pa_closed20_du_resume_20261201_r1'
sys.path.insert(0,str(q));import unified_dispatcher as d
read=lambda p:json.loads(p.read_bytes())
rows=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()));prev=next(x for x in rows if x['id']==old.name)
assert prev['status']=='failed' and read(Path(prev['lease']))['status']=='idle'
pid=read(q/(old.name+'.result.json'))['worker_pid'];assert not (Path('/proc')/str(pid)).exists()
w.mkdir();(w/'tmp').mkdir();(w/'artifacts').mkdir();(w/'runtime').symlink_to(old/'runtime',target_is_directory=True)
for p in old.glob('*.py'):shutil.copy2(p,w/p.name)
shutil.copy2(old/'CONTRACT.json',w/'CONTRACT.json')
os.link(old/'artifacts/latest.pt',w/'source.pt')
env={k:v.replace(str(old),str(w)) for k,v in read(old/'ENV.json').items()};(w/'ENV.json').write_text(json.dumps(env))
code="""from pathlib import Path
import torch,json,sys
w=Path(sys.argv[1]);old=Path(sys.argv[2]);cp=torch.load(w/'source.pt',map_location='cpu',weights_only=False)
(w/'BUDGET.json').write_text(json.dumps(cp['budget']))
h=list(map(json.loads,(old/'artifacts/health.jsonl').read_bytes().splitlines()))
(w/'artifacts/health.jsonl').write_text(''.join(json.dumps(x)+'\\n' for x in h if x['iteration']<=cp['iteration']))
prev=json.loads((old/'BUDGET.json').read_bytes())
(w/'RECOVERY.json').write_text(json.dumps(dict(iteration=cp['iteration'],restored_steps=cp['training_completed'],discarded_controls=prev['training_completed']-cp['training_completed'],reason='du scanned a concurrently removed scipy temporary file')))
"""
subprocess.run([prev['command'][0],'-Bc',code,str(w),str(old)],env=dict(os.environ,**dict(env,CUDA_VISIBLE_DEVICES='')),check=True)
for p in (old/'artifacts').glob('eval_*.json'):shutil.copy2(p,w/'artifacts'/p.name)
for name in ['BEST.json','best.pt']:shutil.copy2(old/'artifacts'/name,w/'artifacts'/name)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pins=read(old/'INPUT_PINS.json')
for name in ['source.pt','ENV.json']:pins[name]=sha(w/name)
(w/'INPUT_PINS.json').write_text(json.dumps(pins));pins['INPUT_PINS.json']=sha(w/'INPUT_PINS.json')
keys=['host','task','method','kind','priority','priority_tier_requested','preferred_gpu','allowed_gpus','require_empty_gpu','measured_peak_mib','peak_mib','output_ceiling_bytes','max_runtime_seconds','training_budget','evaluation_budget','automatic_retry','guard_retry','auto_extend']
j={k:prev[k] for k in keys}
j.update(id=w.name,status='queued',dependencies=[],workdir=str(w),artifact_path=str(w),command=[prev['command'][0],'-Bu',str(w/'train.py')],env=env,log=str(w/'train.log'),supervisor_log=str(w/'guard.log'),resume_checkpoint=str(w/'artifacts/latest.pt'),transfer_manifest=pins,authorization=dict(authorized=True,evidence='Continue user authorized training after recoverable supervisor failure'))
with (q/'queue.lock').open('a') as lock,(Path(d.C['lease_root'])/'.unified_queue_allocation.lock').open('a') as al:
 fcntl.flock(lock,fcntl.LOCK_EX);fcntl.flock(al,fcntl.LOCK_EX)
 rows=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()))
 assert d.verified(j) and d.zz_gate() and d.storage_ok() and d.mem()>.4
 g,u,t,f=map(str.strip,d.command(['nvidia-smi','--id=1','--query-gpu=index,uuid,memory.total,memory.free','--format=csv,noheader,nounits']).split(','))
 others=d.active_leases(int(g),u);ok,why=d.admission(j,int(g),u,int(t),int(f),others);assert ok,why
 assert all(x['id']!=w.name for x in rows);rows.append(j);d.save_queue(rows)
 d.start(j,int(g),u,int(t),others);d.save_queue(rows)
print(json.dumps(dict(status=j['status'],gpu=j['gpu'],recovery=read(w/'RECOVERY.json'))))

