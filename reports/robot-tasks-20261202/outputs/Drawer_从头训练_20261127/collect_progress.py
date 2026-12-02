"""Copy launch evidence, recent PPO telemetry and the latest natural-start replay."""
from pathlib import Path
import io
import json
import sys
import tarfile

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/'tmp/drawer_grasp_restore_20261114'))
from drawer_zz_ssh import run,run_python
job=sys.argv[1] if len(sys.argv)>1 else 'drawer_fresh_train_20261127_r4'
assert job in ('drawer_fresh_train_20261127_r4','drawer_fresh_train_20261129_r1',
               'drawer_fresh_train_20261130_r1','drawer_fresh_train_20261130_r2',
               'drawer_fresh_train_20261130_r3','drawer_fresh_train_20261201_r1','drawer_fresh_train_20261201_r2')
root='/data-training/zz/claude_robot_rl/out/'+job
local=here/job
local.mkdir(exist_ok=True)
names=['RUN_CONTRACT.json','REGISTERED.json','initialization.json','health.jsonl','natural_eval.jsonl']
query=run_python('zz-drawer',("""from pathlib import Path
import json
r=Path("""+repr(root)+""")
names="""+repr(names)+"""
if (r/'rollouts.jsonl').exists(): names.append('rollouts.jsonl')
if (r/'natural_eval.jsonl').exists():
    last=json.loads((r/'natural_eval.jsonl').read_text().splitlines()[-1])
    names.append(last['video'])
    trace='natural_%04d_grip.npz'%last['episode_batch']
    if (r/trace).is_file():names.append(trace)
print(json.dumps([n for n in names if (r/n).is_file()]))
""").encode())
query.check_returncode()
names=json.loads(query.stdout)
assert all(n.replace('_','').replace('.','').isalnum() and n==Path(n).name for n in names)
res=run('zz-drawer','cd '+root+' && tar czf - '+' '.join(names))
res.check_returncode()
with tarfile.open(fileobj=io.BytesIO(res.stdout),mode='r:gz') as archive:
    for f in archive:
        assert f.name in names and f.isfile()
        destination=local/f.name
        temp=destination.with_suffix('.partial')
        temp.write_bytes(archive.extractfile(f).read())
        temp.replace(destination)
rows=[json.loads(row) for row in (local/'health.jsonl').read_text().splitlines() if row] if 'health.jsonl' in names else []
evaluations=(local/'natural_eval.jsonl').read_text().splitlines() if 'natural_eval.jsonl' in names else []
print(json.dumps(dict(latest=rows[-1] if rows else None,total_updates=sum(r['optimizer_steps'] for r in rows),
                      evaluation=json.loads(evaluations[-1]) if evaluations else None),ensure_ascii=False))

