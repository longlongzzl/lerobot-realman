from pathlib import Path
import sys,os,json,time,tempfile,statistics,subprocess
w=Path('/myhome/lpy/pa_relocated_acquire_first_20261117_r1/mirror/pa_cp2262_recipe_closed20_scratch50m_7009_20261129_r2')
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue')
j=next(x for x in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if x['id']==w.name); lease=json.loads(Path(j['lease']).read_bytes());pid=lease['worker_pid'];print('filesystem',subprocess.getoutput('stat -f -c %T '+str(w)))
src=(w/'BUDGET.json').read_bytes();times=[]
with tempfile.TemporaryDirectory(dir=w/'tmp') as t:
 p=Path(t)/'timing.tmp';dst=p.with_suffix('.json')
 for i in range(24):
  start=time.monotonic()
  with p.open('wb') as f:f.write(src);f.flush();os.fsync(f.fileno())
  p.replace(dst);times.append(1000*(time.monotonic()-start))
print('atomic_median_mean_ms',statistics.median(times),statistics.mean(times))
a=w/'artifacts'; h=list(map(json.loads,(a/'health.jsonl').read_bytes().splitlines()))
for l in (w/'train.py').read_text().splitlines():
 if 'before(kind,n);out' in l:print(l.strip())
print('GPU 10s samples',subprocess.getoutput('nvidia-smi dmon -i 1 -s u -c 10'))

