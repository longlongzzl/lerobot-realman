from pathlib import Path
import base64,subprocess
d=Path(__file__).resolve().parent
s=(d.parent/'pen_truebox_ppo_20261129/short.py').read_text()
def rep(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
rep('eval_pen_oracle_transfer_2222_20261130_r1','eval_pen_redo_support_2222_20261201_r1')
rep('A.mkdir(parents=True,exist_ok=True)',"assert not W.exists(); A.mkdir(parents=True)")
rep("cfg['id']=W.name;", "cfg['id']=W.name;cfg['transfer_model']=str(main/'artifacts/latest.pt');cfg['transfer_hash']=sha(main/'artifacts/latest.pt');")
rep('evaluation_episodes=32','evaluation_episodes=128')
rep('seed=223011,scene_seeds=[223011]','seed=237022,scene_seeds=[237022]')
rep('Frozen prepared-grasp PPO with segmentation boxes','Contact-free boundary starts and frozen PPO under deterministic paired exploration noise')
rep('ordinary clean-stable ever and end-held count; aligned prefix lanes diagnostic','clean first grasp within 40 controls from each contact-free diagnostic start')
rep("ck,Path(cfg['ready_bank'])","ck,W/'curriculum_source.npz',Path(cfg['ready_bank'])")
a=s.index("p=W/'research_probe.py'");b=s.index("(W/'native.py')",a)
edits=''
for name,src in [('research_probe.py',d/'contact_support.py'),('neutral.py',d/'neutral.py'),('curriculum_source.npz',d/'tmp/curriculum_source.npz')]:
    edits+="(W/"+repr(name)+").write_bytes(__import__('base64').b64decode("+repr(base64.b64encode(src.read_bytes()).decode())+"))\n"
s=s[:a]+edits+s[b:]
compile(s,'stage','exec')
ssh=['D:/Program Files/Git/usr/bin/ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-p','2222','py@166.111.86.36']
subprocess.run(ssh+['/usr/bin/python3 -'],input=s.encode(),check=True)
