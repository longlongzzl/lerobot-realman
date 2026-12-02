from pathlib import Path
import hashlib,json,subprocess
base=Path('/home/lpy/claude_exp')
w=base/'ours_tower_carry_pad_target_s1_22_20261201_r1'; a=w/'artifacts/native'
sp=json.loads((w/'LONG_SPEC.json').read_bytes())
e=json.loads((a/'evaluation_0410.json').read_bytes())
assets=Path(sp['queue_environment']['MS_ASSET_DIR']);u=assets/'data/robots/RM75_gripper/RM75-B/urdf'
print(json.dumps(dict(checkpoints=[p.name for p in a.glob('*.pt')],stored=[p.name for p in a.iterdir() if 'POSE' in p.name or 'RESET' in p.name or 'HOME' in p.name],digest=e['model_digest'],assets=str(u),files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in u.glob('*.urdf')},gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader,nounits'],universal_newlines=True).splitlines(),scene_keys=list(e['scenes'][1]),role=list(sp['queue_environment']))))
