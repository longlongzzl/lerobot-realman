from pathlib import Path
import hashlib,json,xml.etree.ElementTree as ET
b=Path('/data4/py');w=b/'codex_tower_open_plateau_ppo_s1_2222_20261130_r2';s=json.loads((w/'LONG_SPEC.json').read_bytes())
a=Path(s['queue_environment']['MS_ASSET_DIR']);out=[]
for p in list((a/'data/robots/RM75_gripper').rglob('*urdf'))+list((a/'robots/RM75_gripper').rglob('RM75-B.urdf')):
    if not p.is_file():continue
    root=ET.parse(p).getroot()
    if root.find(".//link[@name='left_pad']") is None:continue
    for name in ['gripper_Left_Support_Link','gripper_Right_Support_Link']:
        for c in root.find("./link[@name='%s']"%name).findall('collision'):
            g=c.find('geometry/mesh');filename=g.attrib['filename'] if g is not None else None
            path=p.parent/filename if filename else None
            out.append([str(p),name,ET.tostring(c,encoding='unicode'),hashlib.sha256(path.read_bytes()).hexdigest() if path and path.is_file() else None])
print(json.dumps(dict(assets=str(a),support=out,links=s['queue_environment'].get('PYTHONPATH','')[:500])))

