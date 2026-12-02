from pathlib import Path
import json,subprocess
w=Path('/home/lpy/claude_exp/ours_tower_carry_pad_target_s1_22_20261201_r1')
n=w/'artifacts/native'
p=w/'artifacts/native.log'
with p.open('rb') as f: f.seek(max(0,p.stat().st_size-24000));lines=f.read().decode(errors='replace').splitlines()
print(json.dumps(dict(gpu=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=name,utilization.gpu,memory.used','--format=csv,noheader,nounits'],universal_newlines=True).strip(),native_files=[p.name for p in n.glob('*.json')],events=[l[-150:] for l in lines if '40670' in l and ('40000/' in l or '1000/' in l) or 'Error' in l][-9:],end=lines[-1][-240:])))
