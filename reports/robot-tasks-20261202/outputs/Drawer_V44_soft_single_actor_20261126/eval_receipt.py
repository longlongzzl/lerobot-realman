"""Publish the verified evaluation blocks for this job in the shared scheduler format."""
import hashlib
import json
import sys
from pathlib import Path

local = Path(__file__).resolve().parent
sys.path.insert(0, str(local.parents[1]/'tmp/drawer_grasp_restore_20261114'))
from drawer_zz_ssh import run_python

job = sys.argv[1]
assert job in ('drawer_v44_soft_eval_round32_20261126_r1','drawer_v44_soft_eval_round256_20261126_r1')
folder = local/job
assert (folder/'COMPLETED.json').is_file()
checked = json.loads((folder/'checked.json').read_text())
hashes = {k:hashlib.sha256((folder/k).read_bytes()).hexdigest() for k in ('tail_results.json','reward_audit.json','COMPLETED.json')}
records = []
for name, row in checked['heldout_postrelease'].items():
    assert row['candidates'] == 16 and row['valid'] == 16 and row['live_grip_target_max_error_rad'] < 2e-5
    records.append(dict(healthy=True, kind='completed postrelease evaluation', variant=name, scene_transitions=16*240,
                        final_returned=row['final'], source='tail_results.json', source_hash=hashes['tail_results.json']))
for name, row in checked['reward_audit'].items():
    assert row['n'] == 16
    records.append(dict(healthy=True, kind='completed paired reward evaluation', variant=name, scene_transitions=16*192,
                        mean_discounted_return=row['mean_discounted_return'], source='reward_audit.json', source_hash=hashes['reward_audit.json']))
script = """
from pathlib import Path
import json,hashlib,os
w=Path('/data-training/zz/claude_robot_rl/out')/job
for n,h in hashes.items():
 assert hashlib.sha256((w/n).read_bytes()).hexdigest()==h
for row in records:
 row['at']=(w/row['source']).stat().st_mtime
output=''.join(json.dumps(row)+'\\n' for row in records)
dest=w/'health.jsonl'
if dest.exists():
 assert dest.read_text()==output
else:
 tmp=w/'health_eval_receipt.tmp'
 with tmp.open('x') as f:
  f.write(output);f.flush();os.fsync(f.fileno())
 os.link(tmp,dest);tmp.unlink()
print(len(records),'completed evaluation blocks')
"""
args = 'job='+repr(job)+'\nhashes='+repr(hashes)+'\nrecords='+repr(records)+'\n'
result = run_python('zz-drawer',(args+script).encode())
print(result.stdout.decode(),result.stderr.decode())
result.check_returncode()
