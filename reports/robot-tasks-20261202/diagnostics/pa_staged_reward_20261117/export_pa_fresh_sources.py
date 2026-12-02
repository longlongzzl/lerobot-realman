import zipfile,io,base64,json
from pathlib import Path
P=Path('/home/lpy/claude_exp/pa_simple_grasp_102k_22_20261125_r1')
S=Path('/home/lpy/claude_exp/pa_home_splitclip_20261101')
b=io.BytesIO()
with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
 for d,pre in [(P,''),(S,'runtime/'),(S/'pick_anything_v11_contact_approach_20261018','runtime/pick_anything_v11_contact_approach_20261018/')]:
  for f in d.iterdir():
   if f.suffix=='.py' or f.name in ['CONTRACT.json','std_camera_dr_v1.json','train_config.json']:z.writestr(pre+f.name,f.read_bytes())
print(json.dumps(dict(b64=base64.b64encode(b.getvalue()).decode())))
