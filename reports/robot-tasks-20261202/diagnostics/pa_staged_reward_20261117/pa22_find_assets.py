import subprocess,json
from pathlib import Path
p=subprocess.run("find /home/lpy/claude_exp /home/lpy/lerobot-sim2real /home/lpy/.maniskill -name collision_model_vhacd.obj -print -quit",shell=True,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,universal_newlines=True)
print(json.dumps(p.stdout))
