import subprocess
from pathlib import Path
print(subprocess.check_output(['nvidia-smi','--id=4','--query-gpu=memory.used,utilization.gpu,power.draw','--format=csv,noheader']).decode().strip())
a=Path('/data-training/zz/claude_robot_rl/out/pa_retry_paired_20261127_r1/control/BUDGET.json');print(a.read_text()[-100:])

