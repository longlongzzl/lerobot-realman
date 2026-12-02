from pathlib import Path
import json
r=Path.cwd();p=r/'closed20_progress_grasp.py';s=p.read_text()
s=s.replace('/myhome/lpy/claude_exp_queue_20261027/claude_queue','/data-training/zz/claude_robot_rl/out/dispatcher_ops16').replace('pa_closed20_batched_ledger_7009_20261130_r1','pa_closed20_migrated_zz_20261130_r1')
(r/'closed20_progress_grasp_zz.py').write_text(s)
root=r.parents[1];f=root/'CURRENT_PA_TRAINING.json'
data=dict(host='zz',gpu=1,id='pa_closed20_migrated_zz_20261130_r1',root='/data-training/zz/claude_robot_rl/out/pa_closed20_migrated_zz_20261130_r1',resumed_iteration=848,resumed_steps=4341760,total_training_steps=50000000,closed_start_fraction=.2,require_empty_gpu=True,source_host='7009',status_script=str(r/'closed20_progress_grasp_zz.py'),migration_receipt=str(r/'stage_start_pa_zz_migration_zz.json'))
f.write_text(json.dumps(data,indent=2),encoding='utf8')
print(f)
