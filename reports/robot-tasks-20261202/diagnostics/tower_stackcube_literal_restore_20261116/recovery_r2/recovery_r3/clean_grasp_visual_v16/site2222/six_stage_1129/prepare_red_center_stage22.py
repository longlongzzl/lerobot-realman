"""Build a CPU-only recipe for the red-center reward from the site-22 transport recipe."""
import base64
import hashlib
import json
from pathlib import Path
import uuid
import zlib

from compare_carry_train_sites import get
from inspect_carry_train_pack import unpack

root = Path(__file__).resolve().parent
source = root / 'red_center_distance_1201'
base = 'stage_carry_train22'
previous, files = get(base)
old_id = previous['SPEC']['id']
job = 'ours_tower_red_center_distance_s1_22_20261201_r1'
old_version = previous['SPEC']['reward_version']
version = 'tower_six_stage_red_center_distance_v5'
nonce = uuid.uuid5(uuid.NAMESPACE_URL, previous['SPEC']['workdir'].replace(old_id, job)).hex

def update(obj):
    encoded = json.dumps(obj).replace(old_id, job).replace(previous['SPEC']['nonce'], nonce)
    return json.loads(encoded.replace(old_version, version))

spec, row = update(previous['SPEC']), update(previous['ROW'])
row['task_version'] = 'Tower-six-stage-red-center-distance-v5'
row['method'] = 'Stepwise 3D distance from opposing pads to red center until grasp, measured closing and ordered placements.'
files.pop('verify_open_plateau.py')
for name in ('literal_two_placements.py', 'verify_red_distance.py', 'verify_six_stage.py',
             'full_task_contract.py', 'action_domain_training_bridge.py', 'native_reference_gate.py'):
    files[name] = (source/name).read_bytes()
for obj in (spec, row):
    obj['green_approach_open_saturation'] = obj.pop('approach_open_saturation')
    obj['red_reach_raw_per_control'] = '-norm(pad_center - red_center) in metres until physical grasp'
    obj['policy_source'] = {name: hashlib.sha256(files[name]).hexdigest() for name in obj['policy_source']}

inner = unpack(base).replace(old_id, job)
body = inner[inner.index('def sha(b):'):]
assert body.count("plateau=proof('verify_open_plateau.py',{})") == 1
body = body.replace("plateau=proof('verify_open_plateau.py',{})","distance=proof('verify_red_distance.py',{})")
body = body.replace('open_plateau=plateau','red_distance=distance')
body = body.replace('passed=True,six_stage=six,initial=initial', 'passed=True,red_distance=distance,ppo_numerics=numeric,six_stage=six,initial=initial')
blob = {k:base64.b64encode(v).decode() for k,v in files.items()}
packed = base64.b64encode(zlib.compress(json.dumps(blob).encode())).decode()
program = inner[:inner.index('SPEC=')] + f'SPEC={spec!r}\nROW={row!r}\nBLOB={packed!r}\n' + body
compile(program, 'stage_red_center22', 'exec')
payload = base64.b64encode(zlib.compress(program.encode()))
wrapper = ("import sys, subprocess, base64, zlib\n"
           f"p=subprocess.run([{row['command'][0]!r},'-B','-'],input=zlib.decompress(base64.b64decode({payload!r})),"
           "stdout=subprocess.PIPE,stderr=subprocess.PIPE)\n"
           "sys.stdout.buffer.write(p.stdout)\nsys.stderr.buffer.write(p.stderr)\nraise SystemExit(p.returncode)\n")
(root/'stage_red_center22.py').write_text(wrapper, encoding='utf8')
print(job, version)
