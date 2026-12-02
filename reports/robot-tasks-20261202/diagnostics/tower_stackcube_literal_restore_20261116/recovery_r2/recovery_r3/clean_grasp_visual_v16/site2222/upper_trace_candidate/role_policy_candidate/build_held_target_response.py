"""Bind one paired target-displacement test to the independently replayed learner."""
from pathlib import Path

here=Path(__file__).resolve().parent
site=here.parents[1]
source=(here/'queue_reference_roles.py').read_text('utf8')
header=(site/'independent_credit_formal_entry.py').read_text('utf8').split('def rank(scene,lane):')[0]
native=header+(here/'held_target_response_body.py').read_text('utf8')
compile(native,'held_target_response','exec')
job='diag_tower_held_goal_response_1640_2222_20261126'
source=source.replace('diag_tower_reference_release_roles_1640_2222_20261126',job)
a=source.index("stage=Path(")
b=source.index("spec={",a)
source=source[:a]+"""D=Path('/data4/py/codex_tower_released_stack_roles_ref095_s1_2222_20261126_r1')
previous=Path('/data4/py/eval_tower_ref_roles_1640_fixed_2222_20261126')
src=json.loads((D/'LONG_SPEC.json').read_bytes())
oldrow=json.loads((D/'row.json').read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
receipt=json.loads((previous/'artifacts/EVALUATION_RECEIPT.json').read_bytes())
assert receipt['passed'] and receipt['episodes']==256 and receipt['optimizer_steps']==receipt['training_steps']==0
recipe=json.loads((previous/'recipe.json').read_bytes())
official=D/'artifacts/native/evaluation_1640.json'
ev=json.loads(official.read_bytes())
cp=Path(recipe['checkpoint'])
assert ev['iteration']==1640 and ev['model_digest']==recipe['model_digest'] and sha(cp)==recipe['weights_sha256']
assert Path(recipe['task'])==D and oldrow['require_empty_gpu'] and src['ppo_gamma']==.95
recipe.update(seeds=[30001,30002,30003,30004],target_translation_m=.03,conditions=[-1,1])
"""+source[b:]
a=source.index("files={'long_entry.py'")
b=source.index("(W/'inputs').mkdir",a)
source=source[:a]+"files={'long_entry.py':"+repr(native)+",'site_entry.py':(D/'site_entry.py').read_text()}\n"+source[b:]
source=source.replace("pins[str(donor)]=recipe['donor_sha']", "pins[str(previous/'artifacts/EVALUATION_RECEIPT.json')]=sha(previous/'artifacts/EVALUATION_RECEIPT.json')")
a=source.index("task_version='")
b=source.index("deterministic=True",a)
source=source[:a]+"""task_version='Tower-released-StackCube-roles-v1',method='From matched HOME runs, move the supported red and blue blocks together by plus or minus 30 mm perpendicular to the natural green carry. Check policy and held-block displacement with a frozen actor.',seed=30001,"""+source[b:]
source=source.replace('measured_peak_mib=7501',"measured_peak_mib=oldrow['measured_peak_mib']")
compile(source,'queue_held_target_response','exec')
(here/'queue_held_target_response.py').write_text(source,'utf8')
