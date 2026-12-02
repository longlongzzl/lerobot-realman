import json
from pathlib import Path
root=Path('/data4/py/codex_tower_green_postlift_stack_s1_2222_20261126_r1')
queue=Path('/data4/py/claude_queue/queue.jsonl')
print(json.dumps(dict(active=[(r['id'],r['status']) for r in map(json.loads,queue.read_bytes().splitlines()) if ('red_topple' in r['id'] or ('tower' in r['id'] and r['status'] in ('running','queued')))],eval_sources={p.name:[(i,l[:190]) for i,l in enumerate(p.read_text().splitlines(),1) if ('physical_quality' in l or 'placement10_flags' in l or 'scene_out' in l or 'original_episode_end_steps' in l)] for p in root.glob('*.py') if 'physical_quality' in p.read_text() and p.stat().st_size<100000})))
