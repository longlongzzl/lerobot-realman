from pathlib import Path
S=Path('/home/lpy/claude_exp/pa_home_splitclip_20261101/pick_anything_v11_contact_approach_20261018')
a=(S/'ppo_rgb_pick_anything_v1.py').read_text().splitlines()
for i,l in enumerate(a):
 if l.startswith('class ') and 'AttnEncoderNCHW' in l:
  print(*(str(j+1)+' '+a[j] for j in range(i,min(i+95,len(a)))),sep='\n')
