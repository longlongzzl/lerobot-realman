from pathlib import Path
S=Path('/home/lpy/claude_exp/pa_home_splitclip_20261101/pick_anything_v11_contact_approach_20261018')
print('\n'.join((S/'parent_v52.py').read_text().splitlines()[2312:2335]))
P=Path('/home/lpy/claude_exp/pa_cp3062_roi_diagnostic_22_20261126_r2')
for p in [*P.glob('*.py'),*S.glob('*.py')]:
 for i,l in enumerate(p.read_text(errors='replace').splitlines()):
  if '"finger_center_distance":' in l or "'finger_center_distance':" in l:print(p.name,i,l[:300])
