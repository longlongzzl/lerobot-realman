from pathlib import Path
import subprocess,shlex,json,hashlib
r=Path.cwd();root=r.parents[1];out=root/'tmp/pa_video_20261201';out.mkdir(exist_ok=True)
d=json.loads((r/'export_pa_video_cp_zz.json').read_text(encoding='utf8'))['data']
a=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-p','60119','-o','IdentitiesOnly=yes','-i','C:/Users/86156/.ssh/codex_zz_60119_ed25519','-o','UserKnownHostsFile='+str(root/'.codex_known_hosts_zz60119'),'zz@61.49.53.31','cat '+shlex.quote(d['path'])]
f=out/'source.pt'
with f.open('wb') as stream:subprocess.run(['D:/Program Files/Git/bin/bash.exe','--noprofile','--norc','-c','exec '+shlex.join(a)],stdout=stream,check=True,timeout=120)
assert hashlib.sha256(f.read_bytes()).hexdigest()==d['sha256']
a=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-b','192.168.101.41','-i','C:/Users/86156/.ssh/codex_readonly_22_v2_ed25519','-o','IdentitiesOnly=yes','lpy@172.31.128.211','cat > /home/lpy/claude_exp/pa_video_source_20261201.pt']
with f.open('rb') as stream:subprocess.run(['D:/Program Files/Git/bin/bash.exe','--noprofile','--norc','-c','exec '+shlex.join(a)],stdin=stream,check=True,timeout=120)
print('Transferred verified model',d['steps'],f.stat().st_size)
