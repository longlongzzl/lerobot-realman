from pathlib import Path
import json
W=Path('/data-training/zz/claude_robot_rl/out/pa_retry_paired_20261127_r1')
for arm in ('control','repair'):
 h=list(map(json.loads,(W/arm/'artifacts/health.jsonl').read_bytes().splitlines()))
 keys=['episodes','verified_first_failure','reopened_after_failure','reclosed_after_failure','regrasped_after_failure','ever_grasp','ever_lift']
 print(arm,{k:sum(x['training_metrics'][k] for x in h) for k in keys},'empty',sum(x['training_metrics']['first_failure_by_reason']['empty_close'] for x in h))

