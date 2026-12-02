from pathlib import Path
import json
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue')
j=next(x for x in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if x['id']=='pa_closed20_batched_ledger_7009_20261130_r1')
lease=json.loads(Path(j['lease']).read_bytes());pid=lease.get('worker_pid')
print(json.dumps(dict(queue_status=j['status'],lease_status=lease['status'],pid=pid,worker_exists=bool(pid and (Path('/proc')/str(pid)).exists()),stop_result=json.loads((q/(j['id']+'.result.json')).read_bytes()))))

