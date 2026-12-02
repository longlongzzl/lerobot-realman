from pathlib import Path
import hashlib,json
w=Path('/myhome/lpy/pa_relocated_acquire_first_20261117_r1/mirror/pa_home_critic_warm_short_7009_20261123_r2')
p=w/'artifacts/resume.pt';h=hashlib.sha256(p.read_bytes()).hexdigest()
assert h=='bc34b249b1f3064bc38bdb7538820039960edd78d6f5bf9ad422fbda907b04b7'
print(json.dumps(dict(checkpoint=str(p),sha256=h,bytes=p.stat().st_size,iteration=3042,runtime=str(w),runtime_files=[x.name for x in w.iterdir() if x.suffix=='.py'])))
