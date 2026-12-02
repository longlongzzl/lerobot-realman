from pathlib import Path
B=Path('/data-training/zz/claude_robot_rl');w=B/'out/pa_grasp_fresh50m_zz_20261126_r1'
print((w/'ENV.json').read_text()[:1600])
p=w/'runtime/pick_anything_v11_contact_approach_20261018/parent_v52.py';print([l for l in p.read_text().splitlines() if 'RM75Robot' in l][:5])
for p in (w/'runtime/pick_anything_v11_contact_approach_20261018/urdf').resolve().rglob('*.urdf'):
 import xml.etree.ElementTree as E
 try:js=E.parse(p).findall('joint')
 except:continue
 if any('gripper' in j.get('name','').lower() for j in js):
  print(p,[(j.get('name'),j.find('mimic').attrib if j.find('mimic') is not None else None) for j in js if j.get('type')!='fixed'][-10:]);break

