from pathlib import Path
import json,subprocess,sys
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue')
j=next(x for x in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if x['id']=='pa_closed20_batched_ledger_7009_20261130_r1');w=Path(j['workdir'])
import tarfile,os,hashlib
out=w.parent/'pa_current_video_export_20261130';out.mkdir(exist_ok=True)
cp=out/'source.pt'
if not cp.exists():os.link(w/'artifacts/latest.pt',cp)
pkg=out/'video_inputs.tar'
with tarfile.open(pkg,'w') as t:
 t.add(cp,arcname='source.pt')
 for p in w.glob('*.py'):t.add(p,arcname=p.name)
 t.add(w/'CONTRACT.json',arcname='CONTRACT.json')
print(json.dumps(dict(path=str(pkg),sha256=hashlib.sha256(pkg.read_bytes()).hexdigest(),bytes=pkg.stat().st_size)))

