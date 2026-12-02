from pathlib import Path
import json
P=Path('/home/lpy/claude_exp/pa_cp3062_roi_diagnostic_22_20261126_r2')
S=Path('/home/lpy/claude_exp/pa_home_splitclip_20261101/pick_anything_v11_contact_approach_20261018')
files=[P/'home_task.py',S/'parent_v52.py',P/'replay_worker.py']
for p in files:
 a=p.read_text().splitlines()
 print(p.name)
 for i,l in enumerate(a):
  if any(x in l for x in ['finger_center','center_pos','finger_mid','arm._target_qpos','selected_action','action_scale','action_lower','finger_pos']):print(i+1,l[:500])
