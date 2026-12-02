from pathlib import Path
p=Path('/home/lpy/anaconda3/envs/maniskill3/lib/python3.9/site-packages/mani_skill/agents/robots/realman')
print((p/'__init__.py').read_text()[:1200])
for f in [p/'realman_with_gripper.py',Path('/home/lpy/claude_exp/pa_home_splitclip_20261101/pick_anything_v11_contact_approach_20261018/pick_anything.py')]:
 a=f.read_text().splitlines()
 for i,l in enumerate(a):
  if 'def tcp_pos' in l or 'class PickAnythingAbsoluteRobot' in l:print(f.name,'\n'.join(a[i:i+6]))

