"""Export exactly the committed Stack policy and its pinned source."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

project = Path('/home/lpy/claude_exp_queue_20261027')
queue = project / 'claude_queue'
job = 'stack_pick_grasp95_fresh_22_20261130_r1'
work = project / job
art = work / 'artifacts'
row = next(json.loads(line) for line in (queue/'queue.jsonl').read_text().splitlines()
           if line.strip() and json.loads(line)['id'] == job)
receipt = json.loads((queue/(job+'.result.json')).read_text())
assert row['status'] not in {'queued', 'starting', 'running'}
assert Path(row['workdir']) == work
assert receipt['exit_code'] == -15 and receipt['observed_peak_mib'] == 21838
sidecar = json.loads((art/'resume.pt.json').read_text())
assert sidecar == {'sha256': 'df52e2f62ab3fa3b7dc2d5ca3801f9ebe24d9ea84dd8c3c7db50f043d81e4faa',
                   'step': 8642560, 'iteration': 211}
assert hashlib.sha256((art/'resume.pt').read_bytes()).hexdigest() == sidecar['sha256']
ledger = json.loads((art/'BUDGET.json').read_text())
assert (ledger['charged_model_steps'], ledger['completed_model_steps'], ledger['actual_optimizer_updates']) == (8683520, 8642560, 26906)
assert ledger['authorized_model_step_cap'] == 23106432
for name, sha in row['transfer_manifest'].items():
    assert hashlib.sha256((work/name).read_bytes()).hexdigest() == sha, name

with tarfile.open(fileobj=sys.stdout.buffer, mode='w|') as bundle:
    meta = json.dumps({'row': row, 'receipt': receipt, 'sidecar': sidecar}).encode()
    info = tarfile.TarInfo('parent_metadata.json')
    info.size = len(meta)
    bundle.addfile(info, io.BytesIO(meta))
    for name in row['transfer_manifest']:
        bundle.add(work/name, arcname=name, recursive=False)
    for name in ('resume.pt','resume.pt.json','BUDGET.json'):
        bundle.add(art/name, arcname='parent_artifacts/'+name, recursive=False)

