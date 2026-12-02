from pathlib import Path
import json
import subprocess
p=Path('/myhome/lpy/claude_exp_7001')
q=p/'claude_queue'
out={'dispatcher':(q/'unified_dispatcher.py').is_file(),'parent_files':(p/'pen_mix_B_4m_replacement_20261120_r1/paper_bound.py').exists(),'reservations':json.loads((q/'user_gpu_reservations.json').read_text()) if (q/'user_gpu_reservations.json').is_file() else None}
if (q/'dispatcher.pid.json').is_file():
    pid=json.loads((q/'dispatcher.pid.json').read_text()).get('pid')
    out['dispatcher_live']=Path('/proc',str(pid)).is_dir()
res=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,name,memory.used','--format=csv,noheader,nounits'],stdout=subprocess.PIPE,universal_newlines=True)
out['gpus']=res.stdout.splitlines()
print(json.dumps(out))
