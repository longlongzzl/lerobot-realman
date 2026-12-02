from pathlib import Path
import json,hashlib,sys,os,subprocess
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue')
j=next(x for x in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if x['id']=='pa_closed20_batched_ledger_7009_20261130_r1')
w=Path(j['workdir']);v=w/'runtime/pick_anything_v11_contact_approach_20261018'
read=lambda p:json.loads(p.read_bytes())
lease=read(Path(j['lease'])); pid=lease['worker_pid']
print('worker',pid,(Path('/proc')/str(pid)/'cmdline').read_bytes().decode().replace('\0',' '))
print('env overrides',[(x.split('=',1)[0],x.split('=',1)[1]) for x in (Path('/proc')/str(pid)/'environ').read_bytes().decode().split('\0') if x.startswith(('STD_','HOME_START_ITER=','PYTHONPATH=','CLAUDE_ITER='))])
print('full reward code',(w/'home_task.py').read_text()[ (w/'home_task.py').read_text().index('def reward('):])
print('robot observation','\n'.join((v/'pick_anything.py').read_text().splitlines()[78:109]))
print('health',read(w/'artifacts/HEALTH.json')['iteration'],read(w/'artifacts/HEALTH.json')['training_completed'])
print('config noise',read(w/'runtime/std_camera_dr_v1.json').get('domain_randomization_config',{}).get('initial_qpos_noise_scale'))
print('live input files match',all(hashlib.sha256((w/k).read_bytes()).hexdigest()==h for k,h in read(w/'INPUT_PINS.json').items()))

