import json
from pathlib import Path

S=Path('/home/lpy/claude_exp/pa_home_splitclip_20261101/pick_anything_v11_contact_approach_20261018')
out={}
base=(S/'ppo_rgb_pick_anything_v1.py').read_text().splitlines()
out['decoder']='\n'.join('%d %s'%(i+1,base[i]) for i in range(415,517))
for f in [S/'ppo_rgb_pick_anything_v1.py',S/'pick_anything.py']:
 s=f.read_text().splitlines()
 keys=('def masks_from_infos','def get_roi','roi_bbox_','attn_mask_','get_segmentation_mask')
 ix={j for i,l in enumerate(s) if any(k in l for k in keys) for j in range(max(0,i-2),min(len(s),i+8))}
 out[f.name]='\n'.join('%d %s'%(j+1,s[j]) for j in sorted(ix))
print(json.dumps(out))

