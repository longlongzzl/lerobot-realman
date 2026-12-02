"""Enter the dispatched Tower run on a memory-qualified empty or shared GPU."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

work = Path(__file__).resolve().parent
spec = json.loads((work/'LONG_SPEC.json').read_bytes())
queue = Path(spec['queue'])
launch = json.loads((queue/(spec['id']+'.launch.json')).read_bytes())
assert launch['id'] == spec['id'] and launch['workdir'] == str(work)
program = queue/'unified_dispatcher.py'
assert hashlib.sha256(program.read_bytes()).hexdigest() == spec['dispatcher_sha256']
parent = Path('/proc', str(os.getppid()), 'cmdline').read_bytes().split(b'\0')
assert os.fsencode(program) in parent and b'--worker' in parent
assert launch['require_empty_gpu'] is False and launch['a6_card_class'] in ('shared', 'empty')
uuid = os.environ['CUDA_VISIBLE_DEVICES']
gpu = launch['gpu']
assert uuid == launch['gpu_uuid'] and gpu in launch['allowed_gpus']
sys.path.insert(0, str(queue))
import unified_dispatcher as dispatcher
residents = dispatcher.active_leases(gpu, uuid)
own = Path(launch['lease'])
assert sum(path == own for path, record in residents) == 1
peers = [record.get('task') for path, record in residents if path != own]
assert len(peers) < 2 and len(launch.get('shared_with', [])) < 2
values = subprocess.check_output(['nvidia-smi', '--id='+uuid,
    '--query-gpu=memory.free,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
free, used, util = map(int, values.strip().split(','))
budget = launch['peak_mib']
assert budget > 0 and free >= budget + 8192
assert hashlib.sha256(Path(spec['checkpoint']).read_bytes()).hexdigest() == spec['checkpoint_sha256']
with (work/'GUARD_CLAIM.json').open('x') as stream:
    json.dump(dict(id=spec['id'], at=time.time(), pid=os.getpid(), gpu=gpu, uuid=uuid,
                   card_class=launch['a6_card_class'], peers=peers, budget_mib=budget,
                   prior_free_mib=free, prior_used_mib=used, prior_util=util), stream)
os.environ.update(TOWER_LONG_NONCE=spec['nonce'], TOWER_SELECTED_GPU_UUID=uuid)
os.execv(sys.executable, [sys.executable, '-B', '-u', str(work/'long_entry.py')])
