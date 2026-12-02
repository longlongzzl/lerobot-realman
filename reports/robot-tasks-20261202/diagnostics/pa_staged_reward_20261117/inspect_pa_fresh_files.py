from pathlib import Path
P=Path('/home/lpy/claude_exp/pa_simple_grasp_102k_22_20261125_r1')
S=Path('/home/lpy/claude_exp/pa_home_splitclip_20261101')
for d in [P,S,S/'pick_anything_v11_contact_approach_20261018']:
 print(d,[(p.name,p.stat().st_size) for p in d.iterdir() if p.suffix in ['.py','.json','.sh']][:100])
print((S/'std_patch.py').read_text()[:4200]);print((S/'asset_cache.py').read_text()[:3100])
