import subprocess,shlex,json,hashlib
from pathlib import Path
r=Path.cwd();out=r.parents[1]/'tmp/pa_migration_zz_20261130';out.mkdir(exist_ok=True)
d=json.loads((r/'poll_pa_migration_capture_7009.json').read_text(encoding='utf8'))['data'];assert d['status']=='ready'
f=out/'migration.tar'
ssh=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-b','192.168.101.41','-o','UserKnownHostsFile='+str(r.parents[1]/'.codex_known_hosts_7009'),'-i','C:/Users/86156/.ssh/codex_monitor_192_168_101_248','-o','IdentitiesOnly=yes','-p','7009','lpy@211.81.55.161','cat /myhome/lpy/pa_relocated_acquire_first_20261117_r1/mirror/pa_migrate_zz_20261130/migration.tar']
with f.open('wb') as dst:subprocess.run(['D:/Program Files/Git/bin/bash.exe','--noprofile','--norc','-c','exec '+shlex.join(ssh)],stdout=dst,check=True,timeout=120)
assert hashlib.sha256(f.read_bytes()).hexdigest()==d['sha256']
ssh=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(r.parents[1]/'.codex_known_hosts_zz60119'),'-i','C:/Users/86156/.ssh/codex_zz_60119_ed25519','-o','IdentitiesOnly=yes','-p','60119','zz@61.49.53.31','cat > /data-training/zz/claude_robot_rl/out/pa_migration_20261130.tar']
with f.open('rb') as src:subprocess.run(['D:/Program Files/Git/bin/bash.exe','--noprofile','--norc','-c','exec '+shlex.join(ssh)],stdin=src,check=True,timeout=120)
print('transferred',d['bytes'],d['sha256'])
