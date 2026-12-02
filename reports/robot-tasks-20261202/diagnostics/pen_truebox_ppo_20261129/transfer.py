import hashlib,subprocess
from pathlib import Path
d=Path(__file__).resolve().parent
digest='3a46b22fd17233b0b1ac54da0658bf1d1fbde5e8f48ffb7f76b66e6669f9f43a'
ssh=['D:/Program Files/Git/usr/bin/ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=10']
old='/myhome/lpy/experiments/pen_pregrasp_brake100_learning_7009_20261114_r1/artifacts/model_it8.pt'
data=subprocess.check_output(ssh+['-o','IdentitiesOnly=yes','-i','C:/Users/86156/.ssh/codex_monitor_192_168_101_248','-o','UserKnownHostsFile=D:/codex_project/机器人/.codex_known_hosts_7009','-p','7009','lpy@211.81.55.161','cat '+old])
assert hashlib.sha256(data).hexdigest()==digest
(d/'tmp'/'prepared_pregrasp_model.pt').write_bytes(data)
dest='/data4/py/pen_oracle_transfer_inputs_20261129'
subprocess.run(ssh+['-p','2222','py@166.111.86.36','mkdir -p '+dest+' && (set -C; cat > '+dest+'/model.pt)'],input=data,check=True)
