from pathlib import Path
import subprocess
B=Path('/home/lpy/claude_exp/pa_home_splitclip_20261101')
S=B/'pick_anything_v11_contact_approach_20261018'
for p in [B/'std_patch.py',S/'parent_v52.py',Path('/home/lpy/claude_exp/pa_cp3062_approach_probe_22_20261126_r1/replay_worker.py')]:
 a=p.read_text().splitlines()
 for i,l in enumerate(a):
  if ('PickAnythingAbsoluteRobot' in l or 'import RM75' in l or 'tcp_pos =' in l):print(p.name,i,l[:250])
for root in ['/home/lpy/anaconda3/envs/maniskill3/lib/python3.9/site-packages/mani_skill']:
 res=subprocess.run(['grep','-rl','--include=*.py','def tcp_pos',root],stdout=subprocess.PIPE)
 print(res.stdout.decode()[:2500])

