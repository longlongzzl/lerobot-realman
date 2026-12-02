from pathlib import Path
import hashlib
import io
import json
import sys
import tarfile
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parents[1]/'tmp/drawer_grasp_restore_20261114'))
from drawer_zz_ssh import run,run_python


def collect(job):
    assert job.startswith('drawer_historical_') and job.replace('_','').isalnum()
    path='/data-training/zz/claude_robot_rl/out/'+job
    query="""from pathlib import Path
import hashlib,json
w=Path(WORK)
files=list(w.glob('rollout_*.mp4'))+list(w.glob('rollout_*.npz'))+list(w.glob('rollout_*.json'))
files += [w/n for n in ('health.jsonl','COMPLETED.json','RUN_CONTRACT.json','SOURCE_MANIFEST.json') if (w/n).exists()]
assert sum(f.stat().st_size for f in files)<150*1024**2
print(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}))
"""
    result=run_python('zz-drawer',('WORK='+repr(path)+'\n'+query).encode());result.check_returncode()
    files=json.loads(result.stdout);dest=OUT/job;dest.mkdir(exist_ok=True)
    missing=[n for n,h in files.items() if not (dest/n).is_file() or hashlib.sha256((dest/n).read_bytes()).hexdigest()!=h]
    if missing:
        assert all(n==Path(n).name and n.replace('_','').replace('.','').isalnum() for n in missing)
        result=run('zz-drawer','tar czf - -C '+path+' '+' '.join(missing),timeout=150);result.check_returncode()
        with tarfile.open(fileobj=io.BytesIO(result.stdout),mode='r:gz') as ar:
            for n in missing:
                b=ar.extractfile(n).read();assert hashlib.sha256(b).hexdigest()==files[n];(dest/n).write_bytes(b)
    print([p.name for p in dest.glob('rollout_*.json')])


if __name__=='__main__':collect(sys.argv[1])
