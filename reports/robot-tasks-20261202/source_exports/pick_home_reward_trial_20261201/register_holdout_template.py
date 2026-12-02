"""Queue the fixed 96-scene, three-policy evaluation after candidate training completes."""
from pathlib import Path
import ast
import fcntl
import hashlib
import json
import os
import sys
import time
base = Path('/myhome/lpy/claude_exp_queue_20261027')
queue = base/'claude_queue'
name = 'eval_pick_home_liftshare_paired_7009_20261201_r1'
training_id = 'ours_pick_home_liftshare_7009_20261201_r1'
control_id = 'ours_pick_dense_home_decay1_finetune_7009_20261201_r1'
eval_template = 'eval_pick_after_grasp_final_video_7009_20261201'
root = base/'pick_home_liftshare_paired_7009_20261201_r1'
sys.path.insert(0,str(queue))
import unified_dispatcher as sched

def rows():
    return [json.loads(x) for x in (queue/'queue.jsonl').read_text().splitlines() if x.strip()]

def main():
    jobs=rows()
    existing=next((r for r in jobs if r['id']==name),None)
    if existing:
        assert existing['workdir']==str(root)
        print(json.dumps({'existing':True,'id':name,'status':existing['status']}))
        return
    exemplar=next(r for r in jobs if r['id']==eval_template)
    a=next(r for r in jobs if r['id']==control_id)
    b=next(r for r in jobs if r['id']==training_id)
    assert a['status']=='completed' and a['exit_code']==0 and b['status'] in ('running','queued','completed','leased','starting')
    assert exemplar['model_training_cap']==0 and exemplar['status']=='completed' and sched.storage_ok()
    root.mkdir(exist_ok=True)
    assert not (root/'train.log').exists()
    for k,v in EVAL_FILES.items():
        ast.parse(v)
        (root/k).write_text(v,encoding='utf-8')
    cfg={'training_a':a['workdir'],'training_b':b['workdir'],'ids':[control_id,training_id],
         'seeds':[942811,942812,942813],'episodes_per_role':96,'model_updates':0}
    (root/'SPEC.json').write_text(json.dumps(cfg,indent=2))
    pins={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file()}
    keys=('host','owner','method','seed','priority','priority_tier_requested','reference_only','current_training_peak_pending',
          'validated_rebuilds','evaluation_peak_covered','original_budget_steps','model_training_cap','segment_training_steps',
          'model_total_iterations','parallel_envs','num_steps','num_minibatches','no_resume_from_foreign_checkpoint',
          'guard_retry','automatic_retry','output_ceiling_bytes','optimizer_updates_per_iteration')
    row={k:exemplar[k] for k in keys if k in exemplar}
    row.update(id=name,status='queued',task='Pick matched lift reward holdout on parent, k1, and liftshare',
        task_version='Pick-held-carry-paired-v1',dependencies=[training_id],allowed_gpus=[1],preferred_gpu=1,
        require_empty_gpu=True,command=[a['command'][0],'-B','-u',str(root/'evaluate.py')], env={'PYTHONDONTWRITEBYTECODE':'1'},
        workdir=str(root),log=str(root/'train.log'),supervisor_log=str(root/'supervisor.log'),
        transfer_manifest=pins, resume_checkpoint=str(root/'unused.pt'),max_runtime_seconds=1800,
        measured_peak_mib=max(exemplar['observed_peak_mib'],9000),diagnostic_rollout_lane_controls=92160,
        short_total_evaluation_lane_controls=92160,released_at=time.time())
    assert row['model_training_cap']==0 and row['parallel_envs']==32 and sched.verified(row) and sched.new_budget(row)
    with (queue/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        current=rows()
        assert not any(r['id']==name for r in current)
        temporary=queue/(name+'.stage.tmp')
        temporary.write_text(''.join(json.dumps(x)+'\n' for x in current+[row]))
        temporary.replace(queue/'queue.jsonl')
    print(json.dumps({'id':name,'status':'queued','after':training_id,'evaluated_lane_controls':92160,'n_per_role':96,'seeds':cfg['seeds']}))

main()

