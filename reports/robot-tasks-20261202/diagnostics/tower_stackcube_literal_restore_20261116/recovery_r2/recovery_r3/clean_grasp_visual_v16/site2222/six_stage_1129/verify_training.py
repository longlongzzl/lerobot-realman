"""Verify the finite training budget and the exact completed learner before final evaluation."""
from pathlib import Path
import json
import os
import subprocess
w=Path('/data4/py/codex_tower_six_stage_contact_s1_2222_20261129_r3')
n=w/'artifacts/native';q=Path('/data4/py/claude_queue')
job='ours_tower_six_stage_contact_s1_2222_20261129_r3'
r=next(x for x in (json.loads(l) for l in (q/'queue.jsonl').open()) if x['id']==job)
health=json.loads((n/'health.jsonl').read_bytes().splitlines()[-1])
assert health['iteration']==2441 and health['model_step']==29995008
cp=n/'milestone_2441.pt'
if not cp.is_file():cp=n/'resume.pt'
code="""
import hashlib,json,sys,torch
from pathlib import Path
from model_runtime import tensor_digest
p=Path(sys.argv[1]);d=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
states=d['optimizer']['state']
steps=set(int(v['step']) for v in states.values())
assert d['model_step']==29995008 and steps=={d['optimizer_steps']} and len(states)==64
assert all(torch.isfinite(v).all() for v in d['agent'].values())
assert all('exp_avg' in state and 'exp_avg_sq' in state and
    all(torch.isfinite(value).all() for value in state.values() if torch.is_tensor(value))
    for state in states.values())
print(json.dumps(dict(model=tensor_digest(d['agent']),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
    step=d['model_step'],adam=d['optimizer_steps'],optimizer_states=len(states),items=len(d['agent']),
    optimizer_moments_finite=True,
    history=[e['iteration'] for e in d['eval_history']])))
"""
p=subprocess.run([r['command'][0],'-B','-c',code,str(cp)],cwd=w,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),capture_output=True,text=True,timeout=90)
if p.returncode:raise RuntimeError(p.stderr[-1600:])
learner=json.loads(p.stdout.strip().splitlines()[-1])
assert learner['adam']==health['Adam_returned']
old=json.loads(Path('/data4/py/codex_tower_green_postlift_red_topple_s1_2222_20261127_r1/artifacts/native/evaluation_2441.json').read_bytes())
original=dict(episodes=old['episodes'],success=old['success'],placement=old['placement_counts'],quality=old['physical_quality_counts'])
paths=sorted(x.name for x in n.glob('evaluation_*.json'))
log=w/'artifacts/native.log'
with log.open('rb') as f:f.seek(0,2);f.seek(max(0,f.tell()-2200));tail=f.read().decode(errors='replace')
import hashlib
read=lambda p:json.loads(p.read_bytes())
result=read(n/'TRAINING_RESULT.json')
manifest=result['eval_history_compact']
iters=list(range(82,2442,82))+[2441]
assert r['status']=='completed' and r['exit_code']==0 and result['passed']
assert result['model_step']==learner['step']==29995008 and result['optimizer_steps']==learner['adam']
assert result['parent_checkpoint'] is None and learner['items']==66 and learner['optimizer_states']==64
assert sorted(e['iteration'] for e in manifest)==iters
assert all(e['episodes']==256 for e in manifest)
for e in manifest:
    path=n/('evaluation_%04d.json'%e['iteration'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==e['sha256']
    assert e['success']==read(path)['success']
final=read(n/'evaluation_2441.json')
assert final['model_digest']==learner['model']
assert final['reward_version']==result['reward_version']=='tower_six_stage_contact_v1'
upper=json.loads((n/'SIX_STAGE_EXPOSURE.jsonl').read_bytes().splitlines()[-1])
assert upper['controls']==sum(upper['counts']['stage_'+str(i)] for i in range(1,7))==29995008
gate=json.loads((n/'RELEASE_EXPOSURE.jsonl').read_bytes().splitlines()[-1])
assert gate['observed_post_control_steps']==29995008 and gate['gamma']==gate['gae_lambda']==.95
print(json.dumps(dict(job_status=r['status'],exit_code=r['exit_code'],checkpoint=str(cp),learner=learner,formals=len(manifest),
    total_formal_episodes=sum(e['episodes'] for e in manifest),final=dict(success=final['success'],quality=final['physical_quality_counts'],
    placement=final['placement_counts']),max_success=max(e['success'] for e in manifest),gate=gate,upper_exposure=upper,baseline_final=original,
    actual_controls=health['counts']['actual_returned'],charged=health['counts']['charged_training_controls'])))
