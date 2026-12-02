"""Enter once through the canonical ZZ dispatcher, verifying the empty-card lease."""
from pathlib import Path
import hashlib,json,os,sys,time,subprocess
w=Path(__file__).resolve().parent
s=json.loads((w/'LONG_SPEC.json').read_bytes());q=Path(s['queue'])
job=json.loads((q/(s['id']+'.launch.json')).read_bytes())
assert job['id']==s['id'] and job['workdir']==str(w)
assert str(q/'ops14c_dispatcher.py') in Path('/proc',str(os.getppid()),'cmdline').read_bytes().replace(b'\0',b' ').decode()
assert b'--worker' in Path('/proc',str(os.getppid()),'cmdline').read_bytes() and not job.get('shared_with')
gpu=os.environ['CUDA_VISIBLE_DEVICES'];assert gpu==job['gpu_uuid'] and job['gpu'] in job['allowed_gpus']
values=subprocess.check_output(['nvidia-smi','--id='+gpu,'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
used,util=map(int,values.strip().split(','))
assert used<=2048 and util<=10,(used,util)
assert not subprocess.check_output(['nvidia-smi','--id='+gpu,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
assert hashlib.sha256((q/'ops14c_dispatcher.py').read_bytes()).hexdigest()==s['dispatcher_sha256']
assert hashlib.sha256(Path(s['checkpoint']).read_bytes()).hexdigest()==s['checkpoint_sha256']
with (w/'GUARD_CLAIM.json').open('x') as out:
    json.dump(dict(id=s['id'],at=time.time(),pid=os.getpid(),gpu=job['gpu'],uuid=gpu,prior_used_mib=used,prior_util=util),out)
os.environ.update(TOWER_LONG_NONCE=s['nonce'],TOWER_SELECTED_GPU_UUID=gpu)
os.execv(sys.executable,[sys.executable,'-B','-u',str(w/'long_entry.py')])
