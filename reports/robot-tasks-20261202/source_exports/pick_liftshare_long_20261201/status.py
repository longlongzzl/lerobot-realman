from pathlib import Path
import json,subprocess
b=Path('/myhome/lpy/claude_exp_queue_20261027')
q=b/'claude_queue'
records=[json.loads(l) for l in (q/'queue.jsonl').read_text().splitlines() if l.strip()]
def endrow(p):
    if not p.is_file():return None
    with p.open('rb') as f:
        size=f.seek(0,2)
        f.seek(max(size-200000,0))
        for l in reversed(f.read().splitlines()):
            try:return json.loads(l)
            except ValueError:pass
def readj(p):return json.loads(p.read_text()) if p.exists() else None
out={}
for name in ('ours_pick_episode_home_step_progress_7009_20261130_r1','ours_pick_home_liftshare_7009_20261201_r1','ours_pick_liftshare_physical_home_scratch_7009_20261201_r1','ours_pick_liftshare_continue_10m_7009_20261201_r1','eval_pick_home_liftshare_paired_7009_20261201_r1'):
    j=next((j for j in records if j['id']==name),None)
    if not j: continue
    r=Path(j['workdir'])
    d={k:j.get(k) for k in ('id','status','reason','gpu','model_training_cap','worker_pid','max_runtime_seconds','supervisor_pid')}
    if j.get('lease'):
        le=readj(Path(j['lease'])) or {}
        d.update(lease_status=le.get('status'),lease_worker_pid=le.get('worker_pid'))
    up=endrow(r/'PPO_UPDATES.jsonl');d['last_update']=up
    log=r/'train.log'
    if log.exists():
        with log.open('rb') as f:
            size=f.seek(0,2)
            f.seek(max(size-10000,0))
            lines=f.read().decode('utf-8','replace').splitlines()
            d['log_tail']=[l[-260:] for l in lines[-5:]]
    for k in ('INITIALIZATION.json','FINETUNE_INITIALIZATION.json'):
        if (r/k).exists():d['init']=readj(r/k)
    if (q/(name+'.result.json')).exists():d['result']=readj(q/(name+'.result.json'))
    d['final_exists']=any(r.glob('runs/*/final_ckpt.pt'))
    u=endrow(r/'fleet_metrics.jsonl')
    if u:d['last_eval']=dict(iteration=u.get('checkpoint_iteration'),n=u['n'],seed=u['seed'],grasp=u['ever']['grasp_ever'],held=u['at_end']['current_lift_hold'],home=u['at_end']['home_current'],recovered=u['ever']['verified_recovered'])
    out[name]=d
out['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.free','--format=csv,noheader'],universal_newlines=True)
print(json.dumps(out,ensure_ascii=True))