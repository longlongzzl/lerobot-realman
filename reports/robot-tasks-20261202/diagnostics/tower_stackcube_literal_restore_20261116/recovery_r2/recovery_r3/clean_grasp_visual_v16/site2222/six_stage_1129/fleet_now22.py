import json,subprocess
def run(args):return subprocess.check_output(['nvidia-smi']+args).decode().strip().splitlines()
print(json.dumps(dict(gpus=run(['--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits']),apps=run(['--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits']))))

