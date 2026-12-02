from pathlib import Path
import json
b=Path('/home/lpy/claude_exp')
out={}
for name in ['pa_closed20_mixed_video_20261130_r1','pa_closed20_video_20261130_r1']:
 w=b/name
 out[name]=dict(files=[dict(name=p.name,bytes=p.stat().st_size) for p in (w/'artifacts').iterdir()],source=(w/'train.py').read_text())
print(json.dumps(out))
