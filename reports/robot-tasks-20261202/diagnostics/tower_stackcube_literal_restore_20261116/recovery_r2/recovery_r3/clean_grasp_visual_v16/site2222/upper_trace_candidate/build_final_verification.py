from pathlib import Path

here=Path(__file__).resolve().parent
source=(here.parent/'confirm_final_credit_learner.py').read_text('utf8')
source=source.replace('upper_credit_s1_2222_20261124_r1_recover410','supported_upper_trace_s1_2222_20261125_r1')
start=source.index("print(json.dumps(dict(job_status=")
source=source[:start]+"""import hashlib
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
gate=json.loads((n/'STAGE_DISCOUNT.jsonl').read_bytes().splitlines()[-1])
assert gate['observed_lane_steps']==29995008 and gate['upper_lambda']==1.0 and gate['lower_gamma']==.95
print(json.dumps(dict(job_status=r['status'],exit_code=r['exit_code'],checkpoint=str(cp),learner=learner,formals=len(manifest),
    total_formal_episodes=sum(e['episodes'] for e in manifest),final=dict(success=final['success'],quality=final['physical_quality_counts'],
    placement=final['placement_counts']),max_success=max(e['success'] for e in manifest),gate=gate,baseline_final=original,
    actual_controls=health['counts']['actual_returned'],charged=health['counts']['charged_training_controls'])))
"""
compile(source,'verify_complete_stage','exec')
(here/'verify_finished_training.py').write_text(source,'utf8')
