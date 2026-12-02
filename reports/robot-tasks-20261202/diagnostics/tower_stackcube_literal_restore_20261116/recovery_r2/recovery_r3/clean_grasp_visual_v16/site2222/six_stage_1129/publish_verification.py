from pathlib import Path
import json
import hashlib

here=Path(__file__).resolve().parent
def data(name):
    reply=json.loads((here/(name+'.result.json')).read_bytes())
    assert reply['rc']==0
    return reply['data']
smoke=data('check_smoke')
prepared=data('stage')
assert prepared['id'].endswith('_r3') and data('queue_smoke')['id'].endswith('_r3')
assert prepared['six_stage']['passed'] and smoke['status']=='completed' and smoke['rc']==0 and smoke['receipt']
counts=smoke['counts']
assert sum(smoke['scenes'][0][:6])+sum(smoke['scenes'][1][:6])==sum(counts[k] for k in ('red_reach','red_close','red_place','green_reach','green_close','green_place'))
assert counts['wrong_before_green_grasp']>0 and counts['legal_release_controls']>0
report=dict(candidate=prepared['id'],source_sha256=hashlib.sha256((here/'literal_two_placements.py').read_text('utf8').encode()).hexdigest(),
            training_steps=0,optimizer_steps=0,prior_policy_green_pickup_contacts=data('prior_green_contacts'),
            cpu=prepared['six_stage'],frozen_prior_policy_evaluation=dict(episodes=64,
              checkpoint='ours_tower_green_postlift_red_topple_s1_2222_20261127_r1/2441',
              simulated_controls=sum(sum(scene[:6]) for scene in smoke['scenes']),**smoke))
out=Path('D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129')
out.mkdir(exist_ok=True,parents=True)
file=out/'奖励验证.json'
file.write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf8')
print(file)

