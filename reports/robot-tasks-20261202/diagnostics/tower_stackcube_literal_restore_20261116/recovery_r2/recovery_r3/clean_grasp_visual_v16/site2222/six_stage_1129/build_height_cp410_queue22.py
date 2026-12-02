from pathlib import Path
from inspect_height_replay_template import wrapper,native
import base64,zlib
h=Path(__file__).resolve().parent
new='eval_tower_cp0410_carry_pad_height_22_20261201_r1'
s=wrapper.replace('ours_tower_six_stage_contact_s1_22_20261130_r1','ours_tower_carry_pad_target_s1_22_20261201_r1').replace('eval_tower_sixstage_home_2441_fixed_22_20261130',new)
s=s.replace("IT=2441;group='fixed'","IT=410;group='fixed'").replace("'tower_six_stage_contact_v1'","'tower_six_stage_carry_pad_target_v4'").replace("seeds=fixed if group.endswith('fixed') else unseen","seeds=fixed[:2]").replace('number_of_envs=32,episodes=256,','number_of_envs=32,episodes=64,')
s=s.replace('Frozen HOME rollout, ordered red and green placements and per-episode contact with red or blue during green approach','Measure finger and cube height on the frozen CP410 evaluation and compare original recorded frames')
v=native[:native.index('def rank(')]+(h/'height_cp410_rollout22.part').read_text('utf8')+'\n'+native[native.index('env=make_env()'):]
assert repr(native) in s
s=s.replace(repr(native),repr(v));compile(s,new,'exec');compile(v,'height_native','exec')
p=base64.b64encode(zlib.compress(s.encode()))
outer="import base64,zlib,subprocess,sys\np=subprocess.run(['/home/lpy/anaconda3/envs/maniskill3/bin/python','-B','-'],input=zlib.decompress(base64.b64decode("+repr(p)+")),stdout=subprocess.PIPE,stderr=subprocess.PIPE)\nprint(p.stdout.decode(),end='')\nprint(p.stderr.decode(),file=sys.stderr,end='')\nraise SystemExit(p.returncode)"
(h/'queue_height_cp410_22.py').write_text(outer,'utf8')

