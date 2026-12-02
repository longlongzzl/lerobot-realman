import json, subprocess, sys
from pathlib import Path
q = next(p for p in (Path('/myhome/lpy/claude_exp_7001/claude_queue'),Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')) if (p/'queue.jsonl').exists())
mem = {k:int(v.split()[0])/1048576 for k,v in (l.split(':',1) for l in Path('/proc/meminfo').read_text().splitlines()) if k in ('MemAvailable','MemTotal','SwapFree')}
out = dict(queue=str(q),ram_gib=mem,gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits']).decode().splitlines())
rows=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()))
out['queued']=sum(r.get('status')=='queued' for r in rows)
out['related']=[{k:r.get(k) for k in ('id','status','gpu','reason')} for r in rows if 'red_center_distance' in r.get('id','')]
if '7001' in str(q):
    job='ours_tower_red_center_distance_s1_7001_20261201_r2'
    w=q.parent/job
    n=w/'artifacts/native'
    out['evals']=[p.name for p in n.glob('evaluation_*.json')]
    out['saved']=[str(p.relative_to(w)) for p in w.rglob('*.pt')]
    for f in ('SIX_STAGE_EXPOSURE.jsonl','original_stack_stats.jsonl'):
        p=n/f
        if p.is_file():out[f]=json.loads(p.read_bytes().splitlines()[-1])
    log=(q/'unified_dispatcher.py').read_text().splitlines()
    out['ram_code']=[l for l in log if 'mem()' in l or "'ram'" in l or 'MemAvailable' in l]
    out['result']=json.loads((q/(job+'.result.json')).read_bytes())
print(json.dumps(out))
