import hashlib,json,subprocess,time
from pathlib import Path
from report import main
d=Path(__file__).resolve().parent
ssh=['D:/Program Files/Git/usr/bin/ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=12','-p','2222','py@166.111.86.36']
root='/data4/py/pen_postgrasp_tighten_20261127_r2/artifacts/'
while True:
 result=subprocess.run(ssh+["cd "+root+" && if test -f FAILURE.json; then cat FAILURE.json; elif test -f COMPLETED.json; then cat COMPLETED.json; else echo '{}'; fi"],capture_output=True,timeout=50)
 if result.returncode:time.sleep(30);continue
 info=json.loads(result.stdout)
 if 'error' in info:raise RuntimeError(info)
 if info.get('zero_updates'):
  for name,h in info['shards'].items():
   assert name in ('replay_until_stable.npz','hold_pose_on_grasp.npz')
   temp=d/'tmp'/(name+'.part')
   with temp.open('wb') as f:subprocess.run(ssh+['cat '+root+name],stdout=f,check=True,timeout=240)
   assert hashlib.sha256(temp.read_bytes()).hexdigest()==h
   temp.replace(d/name)
  main();break
 time.sleep(30)

