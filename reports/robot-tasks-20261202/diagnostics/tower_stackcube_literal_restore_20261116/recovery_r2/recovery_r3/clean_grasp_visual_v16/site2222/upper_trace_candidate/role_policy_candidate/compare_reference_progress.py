"""Compare equal-step native evaluation and optimization receipts with the original Stack reference."""
from pathlib import Path
import json

base=Path('/data4/py')
current=base/'codex_tower_released_stack_roles_ref095_s1_2222_20261126_r1/artifacts/native'
reference=base/'codex_tower_phase_handoff_s1_2222_20261123_r3/artifacts/native'
exposure={r['iteration']:r for line in (current/'RELEASE_EXPOSURE.jsonl').read_bytes().splitlines() if (r:=json.loads(line))}

def outcomes(e):
    placement=e['placement_counts']
    quality=e['physical_quality_counts']
    return dict(red_grasp=quality['grasp3_counts'][0],red_lift=quality['stable_lift4cm10_counts'][0],
                lower=placement['ab_released_stable10'],green_grasp=quality['grasp3_counts'][1],
                green_lift=quality['stable_lift4cm10_counts'][1],upper=placement['both_released_good10'],full=e['success'])

rows=[]
prev=0
for path in sorted(current.glob('evaluation_*.json')):
    x=json.loads(path.read_bytes())
    y=json.loads((reference/path.name).read_bytes())
    it=x['iteration']
    gate=exposure[it]
    assert x['episodes']==y['episodes']==256 and x['training_model_step']==y['training_model_step']==gate['observed_post_control_steps']
    matches=0
    for a,b in zip(x['scenes'],y['scenes']):
        assert a['seed']==b['seed'] and a['episodes']==b['episodes']==32
        aq,bq=a['physical_quality'],b['physical_quality']
        keys=('grasp3_flags','stable_lift4cm10_flags','placement10_flags','placement_end_flags')
        matches+=sum(a['success_flags'][i]==b['success_flags'][i] and
            a['original_episode_end_steps'][i]==b['original_episode_end_steps'][i] and all(aq[k][i]==bq[k][i] for k in keys)
            for i in range(32))
    cumulative=gate['latched_post_control_steps']
    rows.append(dict(iteration=it,steps=x['training_model_step'],same_model=x['model_digest']==y['model_digest'],
        same_256_episode_flags=matches,updates_current=x['optimizer_steps'],updates_reference=y['optimizer_steps'],
        upper_exposure_interval=cumulative-prev,upper_exposure_total=cumulative,
        upper_supported_total=gate['latched_and_still_supported'],current=outcomes(x),reference=outcomes(y)))
    prev=cumulative
print(json.dumps(dict(rows=rows)))
