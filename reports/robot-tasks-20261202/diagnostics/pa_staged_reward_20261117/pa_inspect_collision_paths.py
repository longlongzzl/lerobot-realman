from pathlib import Path
import json
w=Path('/home/lpy/claude_exp/pa_closed20_mixed_video_20261130_r1')
v=w/'runtime/pick_anything_v11_contact_approach_20261018'
p=v/'urdf'
print(json.dumps(dict(parent=[line for line in (v/'parent_v52.py').read_text().splitlines() if 'ASSET_ROOT' in line][:5],root=str(p.resolve()),assets=[(i.name,[k.name for k in i.iterdir()][:8]) for i in list(p.glob('*'))[:3] if i.is_dir()],patch=[l for l in (w/'runtime/std_patch.py').read_text().splitlines() if 'visdex' in l.lower() or 'asset_root' in l.lower()][:35])))
from pathlib import Path
import json
w=Path('/data-training/zz/claude_robot_rl/out/pa_closed20_du_resume_20261201_r1')
v=w/'runtime/pick_anything_v11_contact_approach_20261018'
p=v/'urdf'
print(json.dumps(dict(parent=[line for line in (v/'parent_v52.py').read_text().splitlines() if 'ASSET_ROOT' in line][:5],root=str(p.resolve()),assets=[(i.name,[k.name for k in i.iterdir()][:8]) for i in list(p.glob('*'))[:3] if i.is_dir()],patch=[l for l in (w/'runtime/std_patch.py').read_text().splitlines() if 'visdex' in l.lower() or 'asset_root' in l.lower()][:35])))
