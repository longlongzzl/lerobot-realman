import hashlib,json
from pathlib import Path
h=Path(__file__).resolve().parent;code=h/'pad_alignment_1201'
out=Path('D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129/指腹闭爪修复')
def read(p):return json.loads(p.read_bytes())
job=read(h/'stage_pad_closure_ordered.result.json')['data']
probe=read(h/'read_pad_native_ordered.result.json')['data']
assert job['passed'] and probe['receipt'] and probe['status']=='completed'
physical=read(out/'脚本双指物理叠放.json')
ordered=read(out/'阶段衔接回归.json')
assert physical['full_stable20'] and ordered['passed']
trace=read(out/'自然轨迹阶段复核.json')
sources={n:hashlib.sha256((code/n).read_bytes()).hexdigest() for n in ('grasp_alignment.py','literal_two_placements.py','full_task_factory.py','action_domain_training_bridge.py','native_reference_gate.py','full_task_contract.py')}
result=dict(revision='tower_six_stage_pad_closure_v3',server='2222',workdir='/data4/py/codex_tower_pad_closure_s1_2222_20261201_r3',
            local_sources=str(code),source_sha256=sources,ready_job=job['id'],training_started=False,
            exercised_checkpoint='1127 CP2441 (frozen)',eval_job='eval_tower_pad_closure_physics_2222_20261201_r3',
            close_probe=probe['groups'],natural_trace=trace,ordered_physics=physical,
            independent_native_receipt=probe['receipt'],bootstrap_and_gradient_checks=job['ppo_numerics']['passed'])
(out/'六阶段指腹闭爪验证.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf8')
print(json.dumps(dict(name=result['revision'],cases=len(trace),groups=len(probe['groups']))))
