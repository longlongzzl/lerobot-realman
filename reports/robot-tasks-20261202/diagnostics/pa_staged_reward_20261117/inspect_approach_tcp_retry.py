from pathlib import Path
import subprocess
B='/home/lpy/claude_exp/pa_home_splitclip_20261101'
A='/home/lpy/anaconda3/envs/maniskill3/lib/python3.9/site-packages/mani_skill/agents/robots'
for root in [B,A]:
 files=subprocess.run(['grep','-rl','--include=*.py','def tcp_pos',root],stdout=subprocess.PIPE).stdout.decode().splitlines()
 for f in [x for x in files if root==B or 'rm75' in x.lower()][:30]:
  a=Path(f).read_text().splitlines()
  for i,l in enumerate(a):
   if 'def tcp_pos' in l:print(f,'\n'.join(a[i:i+6]))


