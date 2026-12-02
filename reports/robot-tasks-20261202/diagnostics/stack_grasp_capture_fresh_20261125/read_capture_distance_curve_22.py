import json
from pathlib import Path
from statistics import mean, median

root=Path('/home/lpy/claude_exp_queue_20261027/stack_grasp_capture_fresh_22_20261125_r1/artifacts')
files=sorted(root.glob('evaluation_*.json'),key=lambda p:int(p.stem.rsplit('_',1)[1]))+[root/'FINAL_EVALUATION.json']
curve=[]
for path in files:
    score=json.loads(path.read_text())
    selected=[row for row in score['per_seed'] if row['mode']=='normal']
    distances=[float(x)*100 for row in selected for x in row['details']['minimum_pad_distance_m']]
    assert len(distances)==score['totals']['normal']['episodes']
    byseed={str(row['seed']):dict(best_cm=min(row['details']['minimum_pad_distance_m'])*100,
                                 median_cm=median(row['details']['minimum_pad_distance_m'])*100)
            for row in selected}
    curve.append(dict(step=score['retained_model_steps'],n=len(distances),best_cm=min(distances),
                      median_cm=median(distances),inside_45mm=sum(x<=4.5 for x in distances),
                      inside_22mm=sum(x<=2.2 for x in distances),
                      seed_41001=byseed['41001'],
                      raw_mean=mean(row['details']['raw_gripper_mean'] for row in selected)))
print(json.dumps(dict(curve=curve)))
