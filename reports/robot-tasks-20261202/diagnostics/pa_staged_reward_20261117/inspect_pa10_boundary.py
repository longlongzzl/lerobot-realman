from pathlib import Path
import json
root=Path('/home/lpy/claude_exp/pa_cp2262_pickhome_scratch_20261201_r1')
q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
j=next(j for j in map(json.loads,(q/'queue.jsonl').read_text().splitlines()) if j['id']==root.name)
c=json.loads((root/'CONTRACT.json').read_text());n=c['num_envs']*c['num_steps'];i=next(i for i in c['eval_rounds'] if i*n>=10000000)
l=json.loads(Path(j['lease']).read_text())
print(json.dumps(dict(round=i,steps=i*n,n=n,job=j['id'],root=j['workdir'],auto_retry=j.get('automatic_retry'),lease=j['lease'],supcmd=Path('/proc',str(l['supervisor_pid']),'cmdline').read_bytes().decode().split(chr(0)),cmd=Path('/proc',str(l['worker_pid']),'cmdline').read_bytes().decode().split(chr(0)),python=j['command'][0])))
