from pathlib import Path
import json
W=Path('/data-training/zz/claude_robot_rl/out/pa_retry_paired_20261127_r1')
Q=W.parent/'dispatcher_ops16'
row=next(x for x in map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()) if x['id']==W.name)
print({k:row.get(k) for k in ('status','reason','lease','worker_pid','supervisor_pid','start_time')})
for f in [W/'guard.log',W/'train.log',Path(row['lease']),Q/(W.name+'.result.json')]:
 if f.is_file():print(f.name,f.read_bytes()[-900:].decode(errors='replace'))

