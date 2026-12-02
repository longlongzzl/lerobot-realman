import base64
import json
from pathlib import Path
import subprocess
import sys

d=Path(__file__).resolve().parent
variant=sys.argv[1]
assert variant in ('original','waived')
run=sys.argv[2] if len(sys.argv)>2 else 'r1'
assert run in ('r1','r2','r3')
job='pen_ready_ppo_'+variant+'_20261127_'+run
src=(d.parent/'pen_aligned_reward_20261127/stage.template').read_text(encoding='utf8')
src=src.replace("W=base/'pen_aligned_reward_20261127_r1'","W=base/"+repr(job))
a=src.index("p=W/'train.py';s=p.read_text()")
b=src.index('# Compile',a)
edit="""p=W/'train.py'
s=replace(p.read_text(),'from ab_observer import Observer','from paired import Observer')
s=s.replace('3997696','32768')
s=replace(s,"u._ready_curriculum_enabled=role=='train'","u._ready_curriculum_enabled=False")
if VARIANT=='waived':
    s=replace(s,'   return value','   closed=info["gripper_closed_fraction"].clamp(0,1)\\n   continuous=reward_candidate.readiness(dict(info,grasp_target_dist=info["ab_reward_distance"]))\\n   value=value+torch.where(info["ab_reward_ready"],(1-continuous)*closed.square(),torch.zeros_like(value))\\n   return value')
p.write_text(s)
p=W/'ab_observer.py'
s=replace(p.read_text(),'(4065536,63524,497)','(8063232,124588,985)')
s=s.replace('counts=[16,32,16]','counts=[32,32]')
p.write_text(s)
p=W/'paper_bound.py'
p.write_text(replace(p.read_text(),'    monitor.start(agent,optimizer,envs,eval_envs)','    next_obs, infos = monitor.start(agent,optimizer,envs,eval_envs)'))
(W/'paired.py').write_bytes(base64.b64decode('BLOB'))
"""
src=src[:a]+edit.replace('VARIANT',repr(variant)).replace('BLOB',base64.b64encode((d/'paired.py').read_bytes()).decode())+src[b:]
src=src.replace("counts=[16,32,16]","counts=[32,32]").replace("recording=str(record)","condition="+repr(variant)+",recording=str(record)")
src=src.replace("training_steps_cap=0,total_steps=0,eval_steps=[]","training_steps_cap=32768,total_steps=8096000,eval_steps=[8096000]")
src=src.replace("training_steps_cap=0,evaluation_steps_cap=23920,optimizer_updates_cap=0","training_steps_cap=32768,evaluation_steps_cap=7616,optimizer_updates_cap=512")
src=src.replace("new_training_steps=0,evaluation_steps_cap=23920","new_training_steps=32768,evaluation_steps_cap=7616")
# The scheduler independently validates the selected GPU, current leases and memory.
gpu=4 if variant=='original' else 5
src=src.replace("c[0]!=4",f"c[0]!={gpu}")
compile(src,'remote_submission','exec')
ssh=['D:/Program Files/Git/usr/bin/ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=10','-p','2222','py@166.111.86.36']
proc=subprocess.run(ssh+['/usr/bin/python3 -'],input=src.encode(),check=True)
