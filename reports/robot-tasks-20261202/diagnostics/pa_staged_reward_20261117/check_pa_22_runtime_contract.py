from pathlib import Path
import json
b=Path('/home/lpy/claude_exp');w=b/'pa_closed20_mixed_video_20261130_r1'
q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
j=next(j for j in map(json.loads,(q/'queue.jsonl').read_text().splitlines()) if j['id']==w.name)
c=json.loads((w/'CONTRACT.json').read_text());p=w/'runtime/pick_anything_v11_contact_approach_20261018/urdf'
print(json.dumps(dict(env=j['env'],command=j['command'],contract={k:c.get(k) for k in ['training_steps','num_envs','iterations','training_reward_stage','eval_rounds']},mesh=str(next(p.glob('*/collision_model_vhacd.obj'))),status=j['status'])))
