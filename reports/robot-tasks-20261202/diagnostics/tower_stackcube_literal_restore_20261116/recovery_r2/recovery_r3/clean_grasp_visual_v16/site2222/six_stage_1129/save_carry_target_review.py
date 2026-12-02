from pathlib import Path
import json,hashlib
h=Path(__file__).resolve().parent;src=h/'carry_pad_target_1201'
out=Path('D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129/闭爪与搬运同一指腹目标')
def read(p):return json.loads(p.read_bytes())
receipt=read(h/'read_carry_pad_pins.result.json')['data']
assert not receipt['in_long_queue']
assert all(hashlib.sha256((src/k).read_bytes()).hexdigest()==v for k,v in receipt['pins'].items())
trials=read(out/'偏心抓取与六阶段实测.json')['cases']
errors=[a['object_xy_error_before_open_mm'] for t in trials for a in t['landings']]
assert all(t['sequence']==[1,2,3,4,5,6] and t['full_stable20'] and not t['collision_ticks'] for t in trials)
replay=read(out/'1127自然轨迹目标复算.json')
summary=dict(server='2222',source=str(src),version=receipt['task_version'],workdir=receipt['directory'],training_queued=receipt['in_long_queue'],source_sha256=receipt['pins'],stage_tests=receipt['stage_tests'],physical_cases=len(trials),physical_placements=len(errors),before_open_xy_error_mm=[min(errors),max(errors)],reward_replay_checkpoint=replay['frozen'],recorded_episodes=replay['episodes'],ordered_success_in_recording=sum(s['ordered_success_episodes'] for s in replay['scenes']))
(out/'版本与验证.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),'utf8')
print(json.dumps({k:summary[k] for k in ['physical_cases','physical_placements','before_open_xy_error_mm','ordered_success_in_recording','training_queued']}))

