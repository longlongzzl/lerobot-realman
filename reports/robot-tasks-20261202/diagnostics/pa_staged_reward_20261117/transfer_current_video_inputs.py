import subprocess,shlex,json,hashlib
from pathlib import Path
r=Path.cwd();p=r.parents[1]/'tmp/pa_current_video_20261130';p.mkdir(exist_ok=True)
d=json.loads((r/'pack_current_pa_video_7009.json').read_text(encoding='utf8'))['data']
ssh=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-b','192.168.101.41','-o','UserKnownHostsFile='+str(r.parents[1]/'.codex_known_hosts_7009'),'-i','C:/Users/86156/.ssh/codex_monitor_192_168_101_248','-o','IdentitiesOnly=yes','-p','7009','lpy@211.81.55.161','cat '+shlex.quote(d['path'])]
f=p/'video_inputs.tar'
with f.open('wb') as out:subprocess.run(['D:/Program Files/Git/bin/bash.exe','--noprofile','--norc','-c','exec '+shlex.join(ssh)],stdout=out,check=True,timeout=120)
assert hashlib.sha256(f.read_bytes()).hexdigest()==d['sha256']
ssh=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-b','192.168.101.41','-i','C:/Users/86156/.ssh/codex_readonly_22_v2_ed25519','-o','IdentitiesOnly=yes','lpy@172.31.128.211','cat > /home/lpy/claude_exp/pa_current_video_inputs_20261130.tar']
with f.open('rb') as inp:subprocess.run(['D:/Program Files/Git/bin/bash.exe','--noprofile','--norc','-c','exec '+shlex.join(ssh)],stdin=inp,check=True,timeout=120)
print('transferred',f.stat().st_size)
