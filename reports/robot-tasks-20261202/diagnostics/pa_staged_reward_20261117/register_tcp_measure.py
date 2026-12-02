import fcntl
import hashlib
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

W = Path('/home/lpy/claude_exp/pa_cp3062_tcp_measure_22_20261126_r1')
Q = Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
D = Q / 'unified_dispatcher.py'
expected = '9fee1d0c4c6389915b819e4c48d8b342bfe8288e64beaab575c307bc2df836f3'
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

assert sha(D) == expected
assert json.loads((W/'ROI_PREFLIGHT.json').read_text())['passed']
inode = str((Q/'dispatcher.lock').stat().st_ino)
holders = [int(s.split()[4]) for s in Path('/proc/locks').read_text().splitlines()
           if ':' + inode + ' ' in s and s.split()[4].isdigit()]
assert any(str(D).encode() in (Path('/proc')/str(pid)/'cmdline').read_bytes()
           for pid in holders)
sys.path.insert(0,str(Q))
spec = importlib.util.spec_from_file_location('canonical_admission',D)
dispatcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dispatcher)
pins = json.loads((W/'INPUT_PINS.json').read_text())
assert 'BUDGET.json' not in {Path(name).name for name in pins}
assert not (W/'artifacts/ONCE.json').exists()
manifest = dict(pins)
manifest[str(W/'INPUT_PINS.json')] = sha(W/'INPUT_PINS.json')
row = dict(id=W.name, host='22', kind='authorized-frozen-policy-data-diagnostic',
    priority=3, priority_tier_requested=3, dependencies=[], status='held', hold_reason='ROI diagnostic preflight',
    command=['/home/lpy/anaconda3/envs/maniskill3/bin/python','-B','-u',str(W/'replay_worker.py')],
    workdir=str(W), artifact_path=str(W), log=str(W/'run.log'), supervisor_log=str(W/'queue_supervisor.log'),
    preferred_gpu=1, measured_peak_mib=8921, reference_only=True, new_variant_peak_measured=False,
    resource_basis='16-env native replay with a single object ROI intervention',
    max_runtime_seconds=1200, guard_retry=True, automatic_retry=False, no_automatic_retry=True,
    resume_checkpoint=str(W/'NO_AUTOMATIC_REPLAY'), transfer_manifest=manifest,
    authorization={'authorized':True,'user_request':'Frozen audit prompted by missed targets in the training camera','scope':'CP3062 frozen ordinary evaluation, seed 300104, 16 native lanes, true box with TCP and physical grasp midpoint measurements, 5120 evaluation controls and zero learning'},
    budget={'physical_control_cap':5120,'optimizer_updates':0,'training_steps':0,'wall_seconds':1200,'output_cap_bytes':536870912},
    env={'PYTHONNOUSERSITE':'1','WANDB_MODE':'disabled','MS_ASSET_DIR':'/home/lpy/.maniskill','OPENBLAS_NUM_THREADS':'1',
         'NO_ALBUMENTATIONS_UPDATE':'1','TMPDIR':str(W/'tmp'),'PA_CANONICAL_JOB_ID':W.name})
with (Q/'queue.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    rows=[json.loads(line) for line in (Q/'queue.jsonl').read_bytes().splitlines() if line.strip()]
    assert not any(job['id']==W.name for job in rows)
    assert dispatcher.mem()>=.4 and dispatcher.storage_ok() and shutil.disk_usage(W).free>3*1024**3
    with (Path(dispatcher.C['lease_root'])/'.unified_queue_allocation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        allowed = []
        for line in dispatcher.command(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.free','--format=csv,noheader,nounits']).splitlines():
            g,u,t,f=[value.strip() for value in line.split(',')]
            ok,_=dispatcher.admission(row,int(g),u,int(t),int(f),dispatcher.active_leases(int(g),u))
            if ok:
                allowed.append(int(g))
        assert allowed and dispatcher.verified(row)
        row.update(status='queued',hold_reason='')
        rows.append(row)
        dispatcher.save_queue(rows)
print(json.dumps(dict(id=W.name,status='queued',admitted_gpu_candidates=allowed,at=time.time())))
