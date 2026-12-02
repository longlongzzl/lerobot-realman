import hashlib
import json
from pathlib import Path
import time

ident='stack_capture_aligned_resume_30m_7009_20261130_r1'
project=Path('/myhome/lpy/claude_exp_queue_20261027')
queue=project/'claude_queue'
work=project/ident
art=work/'artifacts'
row=next(row for line in (queue/'queue.jsonl').read_text().splitlines() if line.strip()
         for row in [json.loads(line)] if row['id']==ident)
assert Path(row['workdir'])==work

def read(path):
    return json.loads(path.read_text()) if path.is_file() else None

def tail(path,size):
    if not path.is_file():
        return []
    with path.open('rb') as out:
        out.seek(max(0,path.stat().st_size-size))
        return out.read().decode(errors='replace').splitlines()

ledger=read(art/'BUDGET.json')
qualification=read(art/'NATIVE_PREFLIGHT.json')
dr=read(art/'HOST_DR_REBUILD_AUDIT.json')
preflight=read(art/'preflight_progress.json')
reuse=read(art/'REUSED_RESET_PREFLIGHT.json')
init=read(art/'RESUME_INIT.json')
zero=read(art/'ZERO_UPDATE_KL.json')
checkpoint=read(art/'resume.pt.json')
checkpoint_sha_verified=False
if checkpoint and checkpoint['step']==ledger['completed_model_steps']:
    digest=hashlib.sha256((art/'resume.pt').read_bytes()).hexdigest()
    checkpoint_sha_verified=read(art/'resume.pt.json')==checkpoint and digest==checkpoint['sha256']
lease=read(Path(row['lease'])) if row.get('lease') else None
if lease and lease.get('worker_pid'):
    proc=Path('/proc',str(lease['worker_pid']),'stat')
    try:
        alive=proc.read_text().rsplit(')',1)[1].split()[19]==lease.get('worker_birth')
    except FileNotFoundError:
        alive=False
else:
    alive=False
keys=('episodes','bilateral_hold_3','held_5','held_at_least_1cm','bilateral_grasp_end','grasp_and_lift','bilateral_hold_5','bilateral_lift_hold_10',
      'bilateral_lift_hold_10_end','stable_released_stack','stack_home_end',
      'reached_capture_22mm','asked_to_close_at_capture','raw_full_open_commands',
      'raw_full_closed_commands','capture_controls')
evaluations=[]
for p in sorted(art.glob('evaluation_*.json'),key=lambda p:int(p.stem.rsplit('_',1)[1])):
    e=read(p)
    evaluations.append(dict(step=e['retained_model_steps'],normal={k:e['totals']['normal'][k] for k in keys}))
final=read(art/'FINAL_EVALUATION.json')
def summarize_geometry(result):
    if result is None:
        return None
    from statistics import median
    metrics={}
    for mode in ('normal','empty'):
        items=[row['details'] for row in result['per_seed'] if row['mode']==mode]
        distances=[d for item in items for d in item['minimum_pad_distance_m']]
        metrics[mode]=dict(closest_pad_m=min(distances),median_closest_pad_m=median(distances),
                           raw_gripper_mean=sum(item['raw_gripper_mean'] for item in items)/len(items))
    return metrics
health=[json.loads(line) for line in tail(work/'health.jsonl',12000)[-4:] if line.startswith('{') and line.endswith('}')]
print(json.dumps(dict(id=ident,host='7009',status=row['status'],gpu=row.get('gpu'),at=time.time(),worker_alive=alive,
    result=read(queue/(ident+'.result.json')),failure=read(art/'COMBINED_FAILURE.json') or read(art/'TRAINING_FAILURE.json'),
    steps=ledger['completed_model_steps'],charged=ledger['charged_model_steps'],updates=ledger['actual_optimizer_updates'],
    dr=dr and dr['passed'],native=qualification and qualification['passed'],rebuilds=len(preflight['rows']) if preflight else 0,
    reuse=reuse and reuse['completed'],resume_init=init, added_steps=ledger['completed_model_steps']-2998272, added_adam=ledger['actual_optimizer_updates']-62464,zero_kl=zero and zero['max_abs_logprob_difference'],
    checkpoint=checkpoint,checkpoint_sha_verified=checkpoint_sha_verified,last_health=health,
    action_domain=read(art/'ACTION_DOMAIN.json'),cpu=read(art/'CPU_RESUME_PREFLIGHT.json'),
    final=final and final['totals'],final_geometry=summarize_geometry(final),evaluations=evaluations,
    terminal_private_128=read(art/'TERMINAL_PRIVATE_128.json'),
    env_counts=read(art/'ENVIRONMENT_COUNTS.json'),complete=read(art/'TRAINING_COMPLETE.json'),
    tail='\n'.join(tail(art/'train.log',14000)[-7:])[-1700:],
    events=[line for line in tail(queue/'events.jsonl',35000) if ident in line][-2:] if row['status']=='queued' else [])))






