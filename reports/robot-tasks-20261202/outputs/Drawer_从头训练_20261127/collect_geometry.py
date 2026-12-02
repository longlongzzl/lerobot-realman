"""Download the actual simulator trace and independently replay the clean-pull predicate."""
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import tarfile
import cv2

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/'tmp/drawer_grasp_restore_20261114'))
from drawer_zz_ssh import run,run_python
job=sys.argv[1]
assert job.startswith(('drawer_fresh_geometry_20261127_r','drawer_fresh_geometry_20261130_r')) and job.rsplit('r',1)[1].isdigit()
work='/data-training/zz/claude_robot_rl/out/'+job
target=here/job
target.mkdir(exist_ok=True)
cmd='cd '+work+' && rg -q PAYLOAD_COMPLETED_SAFE_EXIT train.log && tar czf - geometry_results.json script_*.json script_*.mp4 RUN_CONTRACT.json REGISTERED.json train.log'
cmd=cmd.replace('rg -q','grep -q')
res=run('zz-drawer',cmd)
if res.returncode:raise RuntimeError(res.stderr.decode())
with tarfile.open(fileobj=io.BytesIO(res.stdout),mode='r:gz') as tar:
    for entry in tar:
        assert entry.isfile() and entry.name==Path(entry.name).name
        (target/entry.name).write_bytes(tar.extractfile(entry).read())
summaries=json.loads((target/'geometry_results.json').read_text())
health=[]
for summary in summaries:
    trace=target/f"script_{summary['seed']}.json"
    rows=json.loads(trace.read_text())
    safe=True
    hold=0
    opened=False
    for row in rows:
        assert all(math.isfinite(row[k]) for k in ('base','lift','tilt','ext','gap'))
        safe &= not row['collision'] and row['base']<=.010 and row['lift']<=.005 and row['tilt']<=math.radians(3)
        hold=hold+1 if safe and row['grasp'] and row['ext']>=.060 else 0
        opened |= hold>=3
    assert opened==summary['clean_open']
    for phase in sorted(set(r['phase'] for r in rows)):
        block=[r for r in rows if r['phase']==phase]
        if len(block)>=3:
            health.append(dict(healthy=True,meaning='recorded finite simulator controls',seed=summary['seed'],
                               phase=phase,controls=len(block),source=trace.name,sha256=hashlib.sha256(trace.read_bytes()).hexdigest()))
    if opened:
        movie=target/f"script_{summary['seed']}.mp4"
        capture=cv2.VideoCapture(str(movie))
        n=int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        assert n==len(rows)//3 and n>0
        for fraction in (.15,.55,.95):
            capture.set(cv2.CAP_PROP_POS_FRAMES,int(fraction*n))
            ok,frame=capture.read()
            assert ok and frame.std()>2
        capture.release()
    print(summary,flush=True)
if len(health)>=3:
    code="""from pathlib import Path
import json,hashlib
w=Path(WORK)
assert 'PAYLOAD_COMPLETED_SAFE_EXIT geometry.py' in (w/'train.log').read_text()
for row in RECORDS:
    assert hashlib.sha256((w/row['source']).read_bytes()).hexdigest()==row['sha256']
path=w/'health.jsonl'
if not path.exists():
    with path.open('x') as f:
        for row in RECORDS:f.write(json.dumps(row)+'\\n')
print('completed physics blocks',len(RECORDS))
"""
    upload=run_python('zz-drawer',('WORK='+repr(work)+'\nRECORDS='+repr(health)+'\n'+code).encode())
    print(upload.stdout.decode());upload.check_returncode()

