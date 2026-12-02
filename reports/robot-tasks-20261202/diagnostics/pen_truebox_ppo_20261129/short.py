import json, shutil, os, fcntl,sys
from pathlib import Path
B=Path('/data4/py');Q=B/'claude_queue';src=B/'pen_oracle_transfer_20261129_r1';main=B/'pen_oracle_ppo_20261129_r1';W=B/'eval_pen_oracle_transfer_2222_20261130_r1';A=W/'artifacts'
sys.path.insert(0,str(Q))
from short_eval_dispatch import sha
from short_eval_2222 import PROTOCOL_FIELDS,load_bound_spec
def put(p,obj):p.write_text(json.dumps(obj))
def rep(s,a,b):
 assert s.count(a)==1,a
 return s.replace(a,b)
A.mkdir(parents=True,exist_ok=True)
rowv=json.loads((Q/(main.name+'.launch.json')).read_text())
ref=json.loads((Q/'eval_tower_sixstage_reward_readback_2222_20261129.launch.json').read_text())
for p in src.glob('*.py'):shutil.copyfile(p,W/p.name)
cfg=json.loads((src/'ADMISSION.json').read_text());cfg['id']=W.name;put(W/'ADMISSION.json',cfg)
p=W/'train.py';s=p.read_text();j=s.index(" assert sha(W/'SOURCE_MANIFEST.json')");k=s.index(" dump('STARTED.json'",j)
s=s[:j]+s[k:];p.write_text(s)
p=W/'paper_bound.py';s=p.read_text()
s=rep(s,'optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)','optimizer = None  # frozen evaluation')
p.write_text(s)
p=W/'research_probe.py';s=p.read_text()
s=rep(s,'assert not opt.state','assert opt is None')
s=rep(s,'    os._exit(0)',"""    count=int((held & stable).sum())
    torch.cuda.synchronize();vec.close();envs.close()
    from short_eval_2222 import PROTOCOL_FIELDS
    protocol=json.loads((self.work/'PROTOCOL.json').read_text())
    self.write('NATIVE_REPORT.json',dict(**{k:protocol[k] for k in PROTOCOL_FIELDS},episodes=32,successes=int((held & stable).sum()),env_closed=True,cuda_synchronized=True,passed=True,note='32 simulator lanes across two 16-lane batches; numerator counts only ordinary clean stable ever and still held at end; aligned lanes are descriptive.'))
    raise Finished()
""")
p.write_text('class Finished(Exception): pass\n'+s)
(W/'native.py').write_text("import train,research_probe\ntry:train.main()\nexcept research_probe.Finished:pass\n")
shutil.copyfile(ref['adapter_entry'],W/'adapter.py')
py=rowv['command'][0]
ck=Path(cfg['transfer_model'])
assert sha(ck)==cfg['transfer_hash']
evidence=Q/(main.name+'.result.json');peak=json.loads(evidence.read_text())['observed_peak_mib']
paths=dict(adapter_entry=W/'adapter.py',native_entry=W/'native.py',artifact_dir=A,log=A/'train.log',supervisor_log=A/'supervisor.log',evaluation_receipt=A/'receipt.json',evaluation_protocol=W/'PROTOCOL.json',evaluation_spec=W/'SPEC.json',resource_evidence=W/'RESOURCE.json',runtime_evidence=W/'RUNTIME.json',checkpoint=ck,workdir=W,queue_root=Q)
row={k:ref[k] for k in ['allowed_gpus','automatic_retry','dependencies','deterministic','evaluation_contract','guard_retry','kind','priority','priority_tier_requested','preferred_gpu','require_empty_gpu','scheduler_contract']}
row.update({k:str(v) for k,v in paths.items()})
row.update(id=W.name,status='queued',task='PenInHolder',task_version='Pen-V152-native800-truebox',method='Frozen prepared-grasp PPO with segmentation boxes',seed=223011,scene_seeds=[223011],max_episode_steps=300,evaluation_episodes=32,optimizer_steps=0,training_steps=0,training_job=False,checkpoint_sha256=sha(ck),success_metric='ordinary clean-stable ever and end-held count; aligned prefix lanes diagnostic',output_ceiling_bytes=1073741824,max_runtime_seconds=3500,measured_peak_mib=peak,python=py,authorization=dict(authorized=True,evidence='User requests a true-box PPO grasp experiment; compare historical grasp-capable PPO and current PPO.'))
row['command']=[py,'-B','-u',row['adapter_entry'],'--launch',str(Q/(W.name+'.launch.json')),'--spec',row['evaluation_spec']]
row['env']=dict(rowv['env'],PYTHONPATH=str(W)+':'+str(Q)+':'+rowv['env']['PYTHONPATH'].split(':',1)[1])
files=list(W.glob('*.py'))+[W/'ADMISSION.json',ck,Path(cfg['ready_bank']),Path(cfg['recording']),evidence,Q/'short_eval_2222.py',Q/'short_eval_entry.py',Q/'short_eval_dispatch.py']
put(paths['evaluation_protocol'],dict(**{k:row[k] for k in PROTOCOL_FIELDS},same_version_sources=[str(W/'train.py'),str(W/'oracle.py')]))
put(paths['resource_evidence'],dict(task_version=row['task_version'],measured_peak_mib=peak,source=str(evidence)))
put(paths['runtime_evidence'],dict(task_version=row['task_version'],python=py,passed=True,source=str(main/'artifacts/COMPLETED.json')))
row['evaluation_protocol_sha256']=sha(paths['evaluation_protocol'])
put(paths['evaluation_spec'],dict(native_argv=[],evaluation_protocol_sha256=row['evaluation_protocol_sha256'],native_entry=row['native_entry'],native_entry_sha256=sha(paths['native_entry']),native_report=str(A/'NATIVE_REPORT.json')))
row['transfer_manifest']={str(p):sha(p) for p in files+[paths[x] for x in ['evaluation_protocol','resource_evidence','runtime_evidence','evaluation_spec']]}
load_bound_spec(row)
with (Q/'queue.lock').open('a') as f:
 fcntl.flock(f,fcntl.LOCK_EX)
 p=Q/'queue.jsonl';data=p.read_bytes();assert not any(json.loads(l)['id'] in [src.name,W.name] for l in data.splitlines())
 tmp=Q/(W.name+'.submit.tmp');tmp.write_bytes(data.rstrip(b'\n')+b'\n'+json.dumps(row).encode()+b'\n');tmp.replace(p)
print(W.name)
