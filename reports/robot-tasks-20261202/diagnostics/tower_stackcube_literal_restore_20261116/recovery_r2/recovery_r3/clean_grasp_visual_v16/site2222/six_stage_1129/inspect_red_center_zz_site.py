from pathlib import Path
import json,hashlib,sys,subprocess
import inspect,time
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
rows=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()))
training=[r for r in rows if r['id'].startswith('ours_tower_') and 'workdir' in r and (Path(r['workdir'])/'LONG_SPEC.json').exists()]
out={'ids':[(r['id'],r['status']) for r in training[-18:]]}
w=q.parent/'ours_tower_camera_boxes_s1_zz_20261122'
if not (w/'LONG_SPEC.json').exists():
    w=Path(training[-1]['workdir'])
spec=json.loads((w/'LONG_SPEC.json').read_bytes());row=json.loads((w/'row.json').read_bytes())
out.update(parent=str(w),row=row,spec=spec,entry=(w/'site_entry.py').read_text(),guard=(w/'long_entry.py').read_text().splitlines()[8],
           env=(w/'TRAIN_ENV.json').read_text(),physx=(w/'physx_readonly_runtime.py').read_text(),
           torch=subprocess.check_output([row['command'][0],'-c','import torch;print(torch.__version__)']).decode().strip())
actual=(q/'unified_dispatcher.py').read_text();out['rules']=[l.strip() for l in actual.splitlines() if any(x in l for x in ('require_empty_gpu','a6_card_class','allowed_gpus','idle_samples'))]
out['dispatcher']=hashlib.sha256((q/'unified_dispatcher.py').read_bytes()).hexdigest()
out['details']=[l for l in actual.splitlines() if any(x in l for x in ("['peak_mib']","['guard_mib']","j['owner']","def measured(","def start(","def job_order("))]
sys.path.insert(0,str(q))
import unified_dispatcher as dispatcher
ready=[r for r in rows if r.get('status')=='queued']
out.update(verify=inspect.getsource(dispatcher.verified),admit=inspect.getsource(dispatcher.admission),
           example={k:v for k,v in ready[0].items() if k not in ('transfer_manifest','env')} if ready else None,
           source_stamp=(q/'unified_dispatcher.py').stat().st_mtime, idle_age=time.time()-(q/'idle_samples.json').stat().st_mtime,
           args_sha=hashlib.sha256((w/'TRAIN_CONFIG.json').read_bytes()).hexdigest())
print(json.dumps(out))
