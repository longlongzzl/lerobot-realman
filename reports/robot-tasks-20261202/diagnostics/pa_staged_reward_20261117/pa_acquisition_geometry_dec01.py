from pathlib import Path
import json
p=Path('/home/lpy/claude_exp/pa_cp2262_pickhome_scratch_20261201_r1/runtime/pick_anything_v11_contact_approach_20261018')
d={}
for f in [p/'parent_v52.py',p/'pick_anything.py']:
 s=f.read_text()
 if 'def _get_object_grasp_point(' in s:
  a=s.index('def _get_object_grasp_point(');d[f.name]=s[a:s.index('\n    def ',a+5)][:1600]
print(json.dumps(d))
