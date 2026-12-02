import json,subprocess
from pathlib import Path
w=Path('/home/lpy/claude_exp/pa_closed20_mixed_video_20261130_r1')
print(json.dumps(dict(sample=subprocess.getoutput("find /home/lpy -path '*/w8jm91ti/collision_model_vhacd.obj' -print -quit 2>/dev/null"),root=[(p.name,str(p.resolve())) for p in (w/'runtime').iterdir() if p.is_symlink()][:12],env=(w/'runtime/std_patch.py').read_text().count('parent'),setup=[l for l in (w/'train.py').read_text().splitlines() if 'asset' in l.lower() or 'VISDEX' in l])))
