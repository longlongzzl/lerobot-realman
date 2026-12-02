"""Read the bounded frozen replay and verify all completed input pins."""
import hashlib
import json
from pathlib import Path

Q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
R=Path('/home/lpy/claude_exp/pa_cp3062_roi_diagnostic_22_20261126_r2')
A=R/'artifacts'
def read(p):return json.loads(Path(p).read_text())
job=next(x for x in map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()) if x['id']==R.name)
receipt={k:job.get(k) for k in ('id','status','exit_code','gpu','reason')}
lease=read(job['lease']) if job.get('lease') else {}
receipt['lease_status']=lease.get('status')
receipt['budget']=read(R/'BUDGET.json')
for n in ('ROI_PROGRESS.json','FAILURE.json'):
    if (A/n).is_file():receipt[n]=read(A/n)
results = A / 'ROI_RESULT.json'
partial = A / 'ROI_PARTIAL.json'
if results.is_file() or partial.is_file():
    receipt['results'] = read(results) if results.is_file() else dict(modes=read(partial))
if job['status']=='completed':
    assert job['exit_code']==0 and lease.get('status')=='idle'
    assert receipt['budget']==receipt['results']['ledger'] and receipt['budget']['evaluation_completed']==15360
    assert receipt['budget']['training_completed']==receipt['budget']['optimizer_attempted']==0
    assert tuple(receipt['results']['modes'])==('original','fixed_center','true_box')
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in read(R/'INPUT_PINS.json').items())
    receipt['trace_sha256']=hashlib.sha256((A/'ROI_TRACE.npz').read_bytes()).hexdigest()
if (R/'run.log').exists():
    receipt['log_tail']=(R/'run.log').read_bytes()[-2900:].decode(errors='replace')
print(json.dumps(receipt))

