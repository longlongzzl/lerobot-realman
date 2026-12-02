from pathlib import Path
import json,runpy
h=Path(__file__).resolve().parent
runpy.run_path(str(h/'save_ordered_pad_review.py'),run_name='__main__')
out=Path('D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129/指腹闭爪修复')
f=out/'六阶段指腹闭爪验证.json'
v=json.loads(f.read_bytes())
pins=json.loads((h/'read_pad_ordered_pins.result.json').read_bytes())['data']
assert v['source_sha256']==pins['pins'] and v['workdir']==pins['workdir']
assert not pins['long_in_queue'] and pins['stages']['unordered_terminal_rejected']
assert len(v['close_probe'])==4
assert all(g['mode'] in ('red','green','natural','home_negative') for g in v['close_probe'])
v.update(remote_verified=pins,physical_task_controls=v['ordered_physics']['control_steps'],
         reference_policy_natural_transport=json.loads((out/'1127自然交接与搬运复核.json').read_bytes()))
f.write_text(json.dumps(v,indent=2,ensure_ascii=False),'utf8')
print(json.dumps(v['close_probe']))

