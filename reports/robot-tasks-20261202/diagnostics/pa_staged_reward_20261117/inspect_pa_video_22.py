from pathlib import Path
import subprocess,json
q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
print(subprocess.getoutput('nvidia-smi --query-gpu=index,name,memory.free --format=csv,noheader'))
w=Path('/home/lpy/claude_exp/pa_cp3062_policy_rgb_22_20261126_r1')
print('runtime exists',w.exists())
print([p.name for p in w.iterdir()][:20] if w.exists() else [])
