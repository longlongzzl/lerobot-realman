from pathlib import Path
B=Path('/home/lpy/claude_exp/pa_home_splitclip_20261101')
for p in [B/'pick_anything_v11_contact_approach_20261018/parent_v52.py', B/'home_task.py',Path('/home/lpy/claude_exp/pa_cp3062_roi_diagnostic_22_20261126_r2/home_task.py')]:
 if not p.exists():continue
 a=p.read_text().splitlines()
 print(p,[(i+1,l[:190]) for i,l in enumerate(a) if 'object_grasp_point =' in l or 'finger_center_distance' in l or (p.name=='home_task.py' and i<17)][:32])
