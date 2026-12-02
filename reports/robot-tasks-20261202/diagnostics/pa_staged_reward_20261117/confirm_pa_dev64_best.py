from pathlib import Path
import json,hashlib
w=Path('/myhome/lpy/pa_relocated_acquire_first_20261117_r1/mirror/pa_lift_credit_s1_long_7009_20261119_r1');p=w/'artifacts/resume.pt'
print(json.dumps(dict(checkpoint=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),runtime=str(w),evaluation=[x.name for x in (w/'artifacts').glob('*2262*')][:25])))
