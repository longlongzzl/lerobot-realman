from pathlib import Path
import json
w=Path('/home/lpy/claude_exp/pa_closed20_mixed_video_20261130_r1')
q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
j=next(j for j in map(json.loads,(q/'queue.jsonl').read_text().splitlines()) if j['id']==w.name)
c=json.loads((w/'CONTRACT.json').read_text());print(json.dumps(dict(env=j['env'],cmd=j['command'],plan={k:c.get(k) for k in ['training_steps','iterations','eval_rounds']},files=[p.name for p in (w/'runtime/pick_anything_v11_contact_approach_20261018').iterdir()],patch=(w/'runtime/std_patch.py').read_text()[:2400])))
