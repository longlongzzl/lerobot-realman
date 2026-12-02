import base64
from pathlib import Path
import subprocess,sys
d=Path(__file__).resolve().parent
src=(d.parent/'pen_aligned_reward_20261127/stage.template').read_text()
revision=sys.argv[1]
assert revision in ['r1','r2','r3']
job='pen_oracle_ppo_20261129_'+revision
src=src.replace("W=base/'pen_aligned_reward_20261127_r1'","W=base/"+repr(job))
def rep(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
paired=(d.parent/'pen_ready_ppo_ab_20261127/paired.py').read_text()
paired=rep(paired,'        bank=[]','        bank=[]\n        probes=[]')
paired=rep(paired,"                state=env.scene.get_sim_state()","                probes.append(__import__('oracle').same_frame_test(agent,env,obs,info,i))\n                state=env.scene.get_sim_state()")
paired=rep(paired,'        cls=type(env)',"        self.write('BEFORE.json',dict(scenes=probes))\n        cls=type(env)")
paired=rep(paired,'        trace=[]','        trace=[]\n        probes=[]')
paired=rep(paired,'            act=self.actions[t].clone()',"""            if t in self.starts:
                i=self.starts.index(t)
                probes.append(__import__('oracle').same_frame_test(agent,u,obs,info,i))
            act=self.actions[t].clone()""")
paired=rep(paired,"ready=ready(u,info),table=", "clean=info['fit_acquisition_clean'],tip_z=info['pen_lower_tip'][:,-1],ready=ready(u,info),table=")
paired=rep(paired,"result.append(dict(start=start","result.append(dict(clean_held_ticks=int((get('clean')&get('held')).sum()),tip_rise_mm=float(1000*(get('tip_z').max()-get('tip_z')[0])),end_held=bool(get('held')[-1]),start=start")
paired=rep(paired,"self.write('EVAL.json',dict(scenes=result","self.write('EVAL_'+str(step)+'.json',dict(scenes=result,probes=probes))\n        self.write('EVAL.json',dict(scenes=result,probes=probes")
paired=paired.replace("self.dir/'evaluation.npz'","self.dir/('evaluation_'+str(step)+'.npz')")
(d/'paired.py').write_text(paired)
a=src.index("p=W/'train.py';s=p.read_text()");b=src.index('# Compile',a)
edit="""p=W/'train.py'
s=replace(p.read_text(),'from ab_observer import Observer','from paired import Observer')
s=s.replace('3997696','131072')
s=replace(s,"u._ready_curriculum_enabled=role=='train'","u._ready_curriculum_enabled=False")
s=replace(s,' cache_preflight.install()', " __import__('oracle').install()\\n cache_preflight.install()")
s=replace(s,'   return value','   closed=info["gripper_closed_fraction"].clamp(0,1)\\n   continuous=reward_candidate.readiness(dict(info,grasp_target_dist=info["ab_reward_distance"]))\\n   return value+torch.where(info["ab_reward_ready"],(1-continuous)*closed.square(),torch.zeros_like(value))')
p.write_text(s)
p=W/'ab_observer.py'
s=replace(p.read_text(),'(4065536,63524,497)','(8063232,124588,985)')
p.write_text(s.replace('counts=[16,32,16]','counts=[32,32]'))
p=W/'paper_bound.py'
s=replace(p.read_text(),'    monitor.start(agent,optimizer,envs,eval_envs)','    next_obs, infos = monitor.start(agent,optimizer,envs,eval_envs)')
s=replace(s,'roi_mask = _bboxes_to_roi_mask(pred_bboxes, H, W)','assert gt_bboxes is not None and gt_bboxes.shape==pred_bboxes.shape\\n        roi_mask = _bboxes_to_roi_mask(gt_bboxes.long(), H, W)')
s=replace(s,'mb_obs[f"roi_bbox_0_{roi_key}"] = b_roi[mb_inds]','assert torch.equal(mb_obs[f"roi_bbox_0_{roi_key}"], b_roi[mb_inds]), "ROI minibatch target mismatch"')
p.write_text(s)
"""
for name in ('paired.py','oracle.py'):
    edit+="(W/"+repr(name)+").write_bytes(base64.b64decode("+repr(base64.b64encode((d/name).read_bytes()).decode())+"))\n"
src=src[:a]+edit+src[b:]
src=src.replace("counts=[16,32,16]","counts=[32,32]").replace("recording=str(record)","condition='oracle',recording=str(record)")
src=src.replace("training_steps_cap=0,total_steps=0,eval_steps=[]","training_steps_cap=131072,total_steps=8194304,eval_steps=[8096000,8194304]")
src=src.replace("training_steps_cap=0,evaluation_steps_cap=23920,optimizer_updates_cap=0","training_steps_cap=131072,evaluation_steps_cap=12400,optimizer_updates_cap=2048")
src=src.replace("new_training_steps=0,evaluation_steps_cap=23920","new_training_steps=131072,evaluation_steps_cap=12400")
compile(src,'submit','exec')
ssh=['D:/Program Files/Git/usr/bin/ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-p','2222','py@166.111.86.36']
subprocess.run(ssh+['/usr/bin/python3 -'],input=src.encode(),check=True)
