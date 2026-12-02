from pathlib import Path
import json
import numpy as np
from analyze import d,records
paths=[d/('pen_redo_grasp_20261201_'+r) for r in ('r2','r3')]
def rows(p,name):
    return [json.loads(line) for line in (p/name).read_text().splitlines() if line.strip()]
def compare_pre():
    obs=[records(p/'eval_8194304_26120111.npz') for p in paths]
    fields=['initial_rgb','initial_state','initial_pen','initial_q','initial_holder','mean','is_grasped','tcp','pen','gripper_closed_fraction']
    return {k:bool(np.array_equal(obs[0][k],obs[1][k])) for k in fields}
def main():
    summary=dict(prior_ordinary=compare_pre())
    h=[rows(p,'history.jsonl') for p in paths]
    by=[rows(p,'by_start.jsonl') for p in paths]
    invariant=('ready','center_ready','added_ready','ready_closed_sum','held_ticks','finger_table_ticks','arm_table_ticks')
    summary['first_batch_training_observables']={k:[s[0][k] for s in h] for k in invariant}
    summary['first_batch_reset_counts_match']=by[0][0]['rows']==by[1][0]['rows']
    summary['first_epoch_actual_updates']=[s[0]['updates']-126636 for s in h]
    summary['rounds']={}
    for i,j in enumerate(('r2','r3')):
        summary['rounds'][j]=[dict(after=x['steps'],updates=x['updates']-(126636 if t==0 else h[i][t-1]['updates']),held_frames=int(x['held_ticks']),clean_held_frames=int(np.array(by[i][t]['rows'])[:,3].sum())) for t,x in enumerate(h[i])]
    (d/'matched_learning.json').write_text(json.dumps(summary,indent=2))
    print(summary['prior_ordinary'],summary['first_batch_reset_counts_match'],summary['first_epoch_actual_updates'])
if __name__=='__main__':main()
