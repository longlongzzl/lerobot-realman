from pathlib import Path
import base64
import subprocess
d=Path(__file__).resolve().parent
def rep(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def encode(b):
    return repr(base64.b64encode(b).decode())
probe=(d/'probe.py').read_text()
probe=rep(probe,"('ppo','reference_arm','reference_jaw','reference')","('reference','across2')")
probe=rep(probe,"if mode=='ppo':baseline","if mode=='reference':baseline")
probe=rep(probe,'     magnitude=0.',"     magnitude=.002 if mode=='across2' else 0.")
probe=rep(probe,'episodes=64','episodes=32')
stage=(d.parent/'pen_truebox_ppo_20261129/short.py').read_text()
stage=stage.replace("eval_pen_oracle_transfer_2222_20261130_r1","eval_pen_redo_reward_2222_20261201_r1")
stage=rep(stage,"cfg['id']=W.name;", "cfg['id']=W.name;cfg['transfer_model']=str(main/'artifacts/latest.pt');cfg['transfer_hash']=sha(main/'artifacts/latest.pt');")
stage=rep(stage,'A.mkdir(parents=True,exist_ok=True)',"assert not W.exists();A.mkdir(parents=True)")
stage=stage.replace('seed=223011,scene_seeds=[223011]','seed=237011,scene_seeds=[237011]').replace('ordinary clean-stable ever and end-held count; aligned prefix lanes diagnostic','native clean and end-held count across reference and two-millimetre offset diagnostic').replace('Frozen prepared-grasp PPO with segmentation boxes','Native first-contact reward correction on matched reference and transverse offset')
a=stage.index("p=W/'research_probe.py'");b=stage.index("(W/'native.py')",a)
edits="""p=W/'clean_fit_state.py'
s=p.read_text()
s=rep(s,'  first_ok=(self.pre_xy<=.001)&(self.pre_rotation<=math.radians(5))&(~self.unsafe)&(~self.pre_collision)','  first_ok=self.first_ok_from_contact')
s=rep(s,'info.update(env._clean_fit_tracker.flags());return obs,info','info.update(env._clean_fit_tracker.flags())\\n  import acquisition_reward as corrected\\n  env._contact_reference=corrected.ContactReference(pen,step)\\n  env._clean_fit_tracker.first_ok_from_contact=env._contact_reference.observe(**corrected.measure(env,info))\\n  return obs,info')
s=rep(s,' info.update(env._clean_fit_tracker.update',' import acquisition_reward as corrected\\n env._clean_fit_tracker.first_ok_from_contact=env._contact_reference.observe(**corrected.measure(env,info))\\n info.update(env._clean_fit_tracker.update')
p.write_text(s)
"""
stage=stage[:a]+edits+"(W/'research_probe.py').write_bytes(__import__('base64').b64decode("+encode(probe.encode())+"))\n(W/'acquisition_reward.py').write_bytes(__import__('base64').b64decode("+encode((d/'acquisition_reward.py').read_bytes())+"))\n"+stage[b:]
compile(stage,'stage','exec')
ssh=['D:/Program Files/Git/usr/bin/ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-p','2222','py@166.111.86.36']
subprocess.run(ssh+['/usr/bin/python3 -'],input=stage.encode(),check=True)
