from pathlib import Path
import sys,inspect,json
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16');sys.path.insert(0,str(q));import unified_dispatcher as d
print(inspect.signature(d.start));print(inspect.getsource(d.start)[-2200:])
print('zzgate',d.zz_gate(),'storage',d.storage_ok(),'mem',d.mem())
print(inspect.getsource(d.allocator_worker_owns_start)[:1300])
b=Path('/data-training/zz/claude_robot_rl/out/pa_grasp_fresh50m_zz_20261126_r1/runtime')
s=(b/'std_patch.py').read_text();print([l for l in s.splitlines() if any(t in l for t in ['/home/lpy','/myhome','/data-training'])])
print('queued',[(x['id'],x['status']) for x in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if x['status']=='queued'][-7:])

