"""Read live Stack continuation evidence from its dispatcher and learner."""
import hashlib
import json
from pathlib import Path

job = 'stack_pick_grasp95_cp211_resume_zz_20261201_r1'
root = Path('/data-training/zz/claude_robot_rl/out')
queue = root/'dispatcher_ops16'
work = root/job
art = work/'artifacts'
row = next(r for line in (queue/'queue.jsonl').read_text().splitlines() if line.strip()
           for r in [json.loads(line)] if r['id']==job)


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def tail(path, n):
    if not path.is_file():
        return []
    with path.open('rb') as stream:
        stream.seek(max(0,path.stat().st_size-n))
        return stream.read().decode(errors='replace').splitlines()


ledger = read(art/'BUDGET.json')
checkpoint = read(art/'resume.pt.json')
confirmed = False
if checkpoint and checkpoint['step']==ledger['completed_model_steps']:
    digest = hashlib.sha256((art/'resume.pt').read_bytes()).hexdigest()
    confirmed = read(art/'resume.pt.json')==checkpoint and digest==checkpoint['sha256']
health = [json.loads(v) for v in tail(work/'health.jsonl',12000)[-4:] if v.startswith('{') and v.endswith('}')]
native = read(art/'NATIVE_PREFLIGHT.json')
progress = read(art/'preflight_progress.json')
reuse = read(art/'REUSED_RESET_PREFLIGHT.json')
zero = read(art/'ZERO_UPDATE_KL.json')
launch = read(queue/(job+'.launch.json'))
result = read(queue/(job+'.result.json'))
keys = ('episodes','reached_capture_22mm','asked_to_close_at_capture','bilateral_hold_3',
        'bilateral_hold_5','bilateral_lift_hold_10')
evaluations = []
for path in sorted(art.glob('evaluation_*.json'),key=lambda p:int(p.stem.rsplit('_',1)[1])):
    score=read(path)
    evaluations.append(dict(iteration=score['iteration'],normal={k:score['totals']['normal'][k] for k in keys}))
lease_path = row.get('lease') or (launch or {}).get('lease')
lease = read(Path(lease_path)) if lease_path else None
p = row.get('worker_pid') or (lease or {}).get('worker_pid')
alive = False
if p:
    try:
        fields = Path('/proc',str(p),'stat').read_text().rsplit(')',1)[1].split()
        expected = (lease or {}).get('worker_birth')
        alive = fields[0]!='Z' and (not expected or fields[19]==str(expected))
    except FileNotFoundError:
        pass
launch_keys = ('gpu','guard_mib','peak_mib','a6_card_class','start_time','admission_evidence')
print(json.dumps(dict(status=row['status'], gpu=row.get('gpu'), worker_pid=p, alive=alive, lease_status=(lease or {}).get('status'),
    launch={k:launch.get(k) for k in launch_keys} if launch else None,
    result=result, failure=read(art/'COMBINED_FAILURE.json') or read(art/'TRAINING_FAILURE.json'),
    completed=ledger['completed_model_steps'], charged=ledger['charged_model_steps'],
    iteration=ledger['completed_iterations'],updates=ledger['actual_optimizer_updates'],
    native=native and native['passed'],rebuilds=len(progress['rows']) if progress else 0,
    reused=reuse and reuse['completed'],init=read(art/'RESUME_INIT.json'),
    zero_kl=zero and zero['max_abs_logprob_difference'],checkpoint=checkpoint,
    checkpoint_verified=confirmed,health=health,evaluations=evaluations,
    goal=read(art/'GRASP95_REACHED.json'),complete=read(art/'TRAINING_COMPLETE.json'),
    tail='\n'.join(tail(art/'train.log',13000)[-8:])[-1800:],
    supervisor='\n'.join(tail(art/'supervisor.log',13000)[-4:])[-1200:],
    events=[e for e in tail(queue/'events.jsonl',60000) if job in e][-3:])))

