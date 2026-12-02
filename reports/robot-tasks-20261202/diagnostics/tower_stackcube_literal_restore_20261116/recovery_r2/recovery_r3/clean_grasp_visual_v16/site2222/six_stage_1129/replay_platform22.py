from pathlib import Path
import json,base64,zlib
w=Path('/home/lpy/claude_exp/eval_tower_release_replay_v19_2441_22_20261122')
q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
r=json.loads((w/'row.json').read_bytes())
print(json.dumps(dict(row={k:v for k,v in r.items() if k not in ('env','transfer_manifest')},env=r['env'],files=list(r['transfer_manifest']),top=[p.name for p in w.iterdir()],shared=[p.name for p in q.glob('*eval*py')],scripts={p.name:p.read_text()[:6500] for p in w.glob('*.py') if 0<p.stat().st_size<=13000})))
