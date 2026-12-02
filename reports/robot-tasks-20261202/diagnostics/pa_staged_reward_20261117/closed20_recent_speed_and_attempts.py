from pathlib import Path
import json,statistics
w=Path('/myhome/lpy/pa_relocated_acquire_first_20261117_r1/mirror/pa_closed20_batched_ledger_7009_20261130_r1')
h=list(map(json.loads,(w/'artifacts/health.jsonl').read_bytes().splitlines()))
window=h[-50:];prev=[x for x in h if x['iteration']<=544][-20:];metrics=[x['natural_start_metrics'] for x in window]
print(json.dumps(dict(rounds=50,seconds=statistics.mean(x['seconds'] for x in window),previous=statistics.mean(x['seconds'] for x in prev),natural={k:sum(y[k] for y in metrics) for k in ['episodes','no_monitored_attempt','ever_grasp','ever_lift','stable_lift_after_retry']})))
