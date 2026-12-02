from pathlib import Path
import json,subprocess,sys
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue')
j=next(x for x in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if x['id']=='pa_closed20_batched_ledger_7009_20261130_r1');w=Path(j['workdir'])
print(subprocess.getoutput('nvidia-smi --query-gpu=index,name,memory.free --format=csv,noheader'))
print((w/'train.py').read_text()[ (w/'train.py').read_text().index(' def evaluate(iteration):'):][:1800])
print('CHECKPOINT', (w/'artifacts/latest.pt').stat().st_size)
print('health',json.loads((w/'artifacts/HEALTH.json').read_text())['iteration'])

