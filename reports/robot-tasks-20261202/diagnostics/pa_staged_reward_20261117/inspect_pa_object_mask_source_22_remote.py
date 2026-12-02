import json,subprocess
from pathlib import Path
S=Path('/home/lpy/claude_exp/pa_home_splitclip_20261101')
parts=[S,Path('/home/lpy/anaconda3/envs/maniskill3/lib/python3.9/site-packages/mani_skill')]
keywords=('roi_bbox_', 'mask_object_', 'mask_0_object', 'segmentation_object', 'object_mask_')
out=[]
for root in parts:
    for f in root.rglob('*.py'):
        if 'runs' in f.parts or '__pycache__' in f.parts:continue
        try:s=f.read_text(errors='replace').splitlines()
        except OSError:continue
        hits=[(i+1,l[:300]) for i,l in enumerate(s) if any(k in l for k in keywords)]
        if hits:out.append(dict(file=str(f),hits=hits[:20]))
print(json.dumps(out))

