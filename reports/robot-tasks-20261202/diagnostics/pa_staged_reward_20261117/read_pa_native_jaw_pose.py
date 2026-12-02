import subprocess,os,json
from pathlib import Path
b=Path('/data-training/zz/claude_robot_rl');w=b/'out/pa_grasp_fresh50m_zz_20261126_r1'
code="""import inspect
from mani_skill.agents.robots.realman import RM75Robot
print(inspect.getfile(RM75Robot));print(RM75Robot.urdf_path)
import xml.etree.ElementTree as e
for j in e.parse(RM75Robot.urdf_path).findall('joint'):
 if 'gripper' in j.get('name','') and j.get('type')!='fixed':print(j.get('name'),j.find('limit').attrib,j.find('mimic').attrib if j.find('mimic') is not None else None)
s=inspect.getsource(RM75Robot)
for l in s.splitlines():
 if 'mimic' in l or 'multiplier' in l or 'Support' in l or 'gear' in l:print(l[:120])
"""
x=subprocess.run([b/'envs/maniskill3/bin/python','-Bc',code],cwd=w,env=dict(os.environ,**json.loads((w/'ENV.json').read_bytes())),capture_output=True,text=True);print(x.stdout[-3600:],x.stderr[-300:])

