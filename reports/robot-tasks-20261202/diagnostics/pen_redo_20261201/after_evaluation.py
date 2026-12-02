from pathlib import Path
import subprocess,sys,time,json
d=Path(__file__).resolve().parent
ssh=['D:/Program Files/Git/usr/bin/ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-p','2222','py@166.111.86.36']
for attempt in range(60):
    cmd='test -s /data4/py/pen_redo_grasp_20261201_r2/artifacts/COMPLETED.json && nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits'
    run=subprocess.run(ssh+[cmd],capture_output=True)
    if run.returncode==0:
        used=[list(map(int,v.split(','))) for v in run.stdout.decode().splitlines()]
        if any(i!=1 and m<512 for i,m in used):
            result=subprocess.run([sys.executable,str(d/'submit_repair.py'),'r3'],capture_output=True)
            if result.returncode==0:
                print(result.stdout.decode(),flush=True);sys.exit()
            err=result.stderr.decode(errors='replace')
            # A visible NVIDIA device may still carry its departing live lease.
            if 'AssertionError' not in err:raise RuntimeError(err)
            print(err[:180],flush=True)
    time.sleep(30)
raise TimeoutError('Waiting for unleased native training device')
