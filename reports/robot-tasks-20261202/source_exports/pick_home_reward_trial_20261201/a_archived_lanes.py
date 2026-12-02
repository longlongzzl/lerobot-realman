from pathlib import Path
import json
r=Path('/myhome/lpy/claude_exp_queue_20261027/pick_dense_home_decay1_finetune_7009_20261201_r1')
def records(name):
 return [json.loads(x) for x in (r/name).read_text().splitlines() if x]
print(json.dumps(dict(lanes=records('HOME_EVAL_LANES.jsonl'),initialized=json.loads((r/'FINETUNE_INITIALIZATION.json').read_text()),
 updates=records('PPO_UPDATES.jsonl'),metrics=records('fleet_metrics.jsonl'))))
