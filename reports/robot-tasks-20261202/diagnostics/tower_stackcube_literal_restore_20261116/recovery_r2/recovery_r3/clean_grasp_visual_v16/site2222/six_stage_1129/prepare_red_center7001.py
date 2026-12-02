"""Build the 7001 job from its verified site recipe and the tested v5 reward."""
import base64
import hashlib
import json
from pathlib import Path
import uuid
import zlib

from compare_carry_train_sites import get
from inspect_carry_train_pack import unpack

root = Path(__file__).resolve().parent
template = 'stage_ppo7001'
site, files = get(template)
tested, reward_files = get('stage_red_center22')
old = site['SPEC']['id']
job = 'ours_tower_red_center_distance_s1_7001_20261201_r2'
nonce = uuid.uuid5(uuid.NAMESPACE_URL, site['SPEC']['workdir'].replace(old, job)).hex
def remap(data):
    raw = json.dumps(data).replace(old,job).replace(site['SPEC']['nonce'],nonce)
    return json.loads(raw)
spec, row = remap(site['SPEC']), remap(site['ROW'])
for name in ('literal_two_placements.py', 'verify_red_distance.py', 'verify_six_stage.py',
             'full_task_contract.py', 'native_reference_gate.py', 'full_task_factory.py',
             'pad_fixture.py', 'grasp_alignment.py', 'verify_pad_geometry.py'):
    files[name] = reward_files[name]
del files['verify_open_plateau.py']
version = tested['SPEC']['reward_version']
old_version = site['SPEC']['reward_version']
bridge = files['action_domain_training_bridge.py']
assert bridge.count(old_version.encode()) == 1 and b"saved_group['decoupled_weight_decay']=False" in bridge
files['action_domain_training_bridge.py'] = bridge.replace(old_version.encode(), version.encode())
source_check = b"assert torch.__version__=='2.6.0+cu124' and not torch.cuda.is_initialized()"
site_check = b"assert torch.__version__=='2.8.0+cu128' and not torch.cuda.is_initialized()"
archive = json.loads((root/'inspect7001_payload.result.json').read_bytes())['data']['bundle']
site_reference = json.loads(zlib.decompress(base64.b64decode(archive)))
assert site_check in base64.b64decode(site_reference['long_entry.py'])
assert files['long_entry.py'].count(source_check)==1
files['long_entry.py'] = files['long_entry.py'].replace(source_check,site_check)
for obj in (spec, row):
    obj['reward_version'] = version
    obj['green_approach_open_saturation'] = obj.pop('approach_open_saturation')
    obj['red_reach_raw_per_control'] = tested['ROW']['red_reach_raw_per_control']
    obj['policy_source'] = {k:hashlib.sha256(files[k]).hexdigest() for k in obj['policy_source']}
for key in ('task_version','method'):
    row[key] = tested['ROW'][key]
assert files['reference/tower_ppo_training.py'] == reward_files['reference/tower_ppo_training.py']
def wrap(name, code):
    compile(code,name,'exec')
    payload = base64.b64encode(zlib.compress(code.encode()))
    source = ("import subprocess,sys,zlib,base64\n"
              f"p=subprocess.run([{row['command'][0]!r},'-B','-'],input=zlib.decompress(base64.b64decode({payload!r})))\n"
              "sys.exit(p.returncode)\n")
    (root/(name+'.py')).write_text(source,'utf8')
base = unpack(template).replace(old,job)
body = base[base.index('def sha(b):'):]
body = body.replace("plateau=proof('verify_open_plateau.py',{})","distance=proof('verify_red_distance.py',{});pad=proof('verify_pad_geometry.py',{})")
body = body.replace("open_plateau=plateau","red_distance=distance,pad_geometry=pad")
blob = base64.b64encode(zlib.compress(json.dumps({k:base64.b64encode(v).decode() for k,v in files.items()}).encode())).decode()
wrap('stage_red_center7001_r2', base[:base.index('SPEC=')]+f'SPEC={spec!r}\nROW={row!r}\nBLOB={blob!r}\n'+body)
queue = unpack('queue_ppo7001').replace(old,job).replace(old_version,version)
start = queue.index('bridge_sha=')
end = queue.index("assert spec['observed_state_width']", start)
queue = queue[:start] + ("assert spec['policy_source']==row['policy_source']=="+repr(spec['policy_source'])+"\n"
    "assert all(hashlib.sha256((WORK/k).read_bytes()).hexdigest()==v for k,v in spec['policy_source'].items())\n"
    "assert hashlib.sha256((WORK/'literal_two_placements.py').read_bytes()).hexdigest()=="
    + repr(hashlib.sha256(files['literal_two_placements.py']).hexdigest()) + "\n") + queue[end:]
start = queue.index("assert proof['open_plateau']")
end = queue.index('\n',start)
queue = queue[:start]+"assert proof['red_distance']['passed'] and proof['pad_geometry']['passed'] and proof['six_stage']['off_center_compensation'] and spec['green_approach_open_saturation']==.70"+queue[end:]
wrap('queue_red_center7001_r2', queue)
print(job, spec['reward_version'], row['priority'], row['training_steps'])
