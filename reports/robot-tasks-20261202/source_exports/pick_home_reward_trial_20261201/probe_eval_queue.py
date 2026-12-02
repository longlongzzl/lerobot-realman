from pathlib import Path
import json
base=Path('/myhome/lpy/claude_exp_queue_20261027')
rows=[json.loads(x) for x in (base/'claude_queue/queue.jsonl').read_text().splitlines() if x]
ev=[r for r in rows if r.get('status')=='completed' and ('pick' in r['id'].lower()) and ('video' in r['id'].lower() or r['id'].startswith('eval_'))]
stripkeys=('id','task','status','workdir','model_training_cap','segment_training_steps','model_total_iterations','original_budget_steps','short_total_evaluation_lane_controls','parallel_envs','num_steps','num_minibatches','require_empty_gpu','dependencies','max_runtime_seconds','reference_only','short_eval_plan','allowed_gpus','observed_peak_mib','host','owner','method','output_ceiling_bytes')
sel=ev[-3:]
ctrl=next(r for r in rows if 'ours_pick_dense_home_decay1_finetune_7009_20261201_r1'==r['id'])
path=base/'claude_queue/unified_dispatcher.py'
src=path.read_text()
start=src.index('def new_budget(');end=src.index('\ndef ',start+1)
print(json.dumps(dict(rows=[{k:r.get(k) for k in stripkeys} for r in sel], extra_keys=list(sel[-1].keys()) if sel else [], budget_fn=src[start:end],ctrls={k:ctrl.get(k) for k in stripkeys})))
