from pathlib import Path
import base64,subprocess
d=Path(__file__).resolve().parent
s=(d.parent/'pen_xy_research12h_20261122/tolerance_probe.py').read_text()
def rep(s,x,y):
    assert s.count(x)==1,x
    return s.replace(x,y)
s=s.replace('import hashlib,os,random','import hashlib,os,random,json')
s=rep(s,'  assert not optimizer.state',"""  assert optimizer is None
  cfg=json.loads((self.work/'ADMISSION.json').read_text())
  agent.load_state_dict(torch.load(cfg['transfer_model'],map_location='cpu',weights_only=False)['model'],strict=True)
  agent.eval()""")
a=s.index('  cases=');b=s.index('  for seed,mode',a)
s=s[:a]+"""  cases=[(237011,m) for m in ('ppo','reference_arm','reference_jaw','reference')]
  total=0
"""+s[b:]
s=rep(s,"magnitude={'zero':0.,'across2':.002,'across5':.005,'along5':.005}[mode]","magnitude=0.")
s=rep(s,"   trace=[];movie=[];effort=[];rewards=[]","""   trace=[];movie=[];effort=[];rewards=[]
   policy=[];native_ready=[];native_clean=[];early_xy=[];early_rotation=[];downstream=[]
   left_force=[];right_force=[];boxes=[]
   seed_row=torch.cat([u.agent.robot.get_qpos(),u.pen.pose.raw_pose,u.holder.pose.raw_pose],1).clone()
   if mode=='ppo':baseline=seed_row;first_image=obs['rgb_0'].clone()
   else:assert torch.equal(seed_row,baseline) and torch.equal(first_image,obs['rgb_0'])
""")
s=rep(s,'    if t==299:break',"""    oracle=torch.stack([obs['roi_bbox_0_'+k] for k in ('gripper','object','holder')],dim=1)
    mu=agent.get_action(obs,None,True)
    assert torch.equal(oracle,agent.feature_net.extractors['rgb_0'].last_gt_bboxes)
    policy.append(arr(mu));boxes.append(arr(oracle))
    tracker=u._clean_fit_tracker
    early_xy.append(arr(tracker.pre_xy).copy());early_rotation.append(arr(tracker.pre_rotation).copy())
    native_clean.append(arr(info['fit_acquisition_clean']).copy())
    native_ready.append(arr(info.get('ab_reward_ready',torch.zeros_like(latched))).copy())
    downstream.append(arr(info.get('clean_carry_floor_bridge_delta',torch.zeros_like(closure if t else lock_fraction))).copy())
    for pad,buffer in [(u.agent.finger1_pad,left_force),(u.agent.finger2_pad,right_force)]:
     buffer.append(arr(u.scene.get_pairwise_contact_forces(pad,u.pen).norm(dim=-1)))
    if t==299:break""")
s=rep(s,'    effort.append(arr(act))',"""    if mode=='ppo':act=mu.clone()
    if mode=='reference_arm':act[:,-1]=mu[:,-1]
    if mode=='reference_jaw':act[:,:7]=mu[:,:7]
    effort.append(arr(act))""")
a=s.index('   shard=self.dir/',s.index("   output[tag+'movie']"))
s=s[:a]+"""   extras=dict(policy=policy,boxes=boxes,native_clean=native_clean,native_ready=native_ready,pre_xy=early_xy,pre_rotation=early_rotation,floor_credit=downstream,left_force=left_force,right_force=right_force)
   for k,v in extras.items():output[tag+k]=np.stack(v)
   p=self.dir/(mode+'.npz')
   np.savez_compressed(p,**{k[len(tag):]:v for k,v in output.items() if k.startswith(tag)})
   manifest[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
   total+=int((info['fit_acquisition_clean']&info['is_grasped']).sum())
   self.write('PROGRESS.json',dict(mode=mode,manifest=manifest))
  torch.cuda.synchronize();eval_envs.close();envs.close()
  from short_eval_2222 import PROTOCOL_FIELDS
  protocol=json.loads((self.work/'PROTOCOL.json').read_text())
  self.write('NATIVE_REPORT.json',dict(**{k:protocol[k] for k in PROTOCOL_FIELDS},episodes=64,successes=total,env_closed=True,cuda_synchronized=True,passed=True))
  raise Finished()
class Finished(Exception):pass
"""
compile(s,'probe','exec');(d/'probe.py').write_text(s)
stage=(d.parent/'pen_truebox_ppo_20261129/short.py').read_text()
stage=stage.replace("eval_pen_oracle_transfer_2222_20261130_r1","eval_pen_redo_audit_2222_20261201_r1").replace('evaluation_episodes=32','evaluation_episodes=64').replace('seed=223011,scene_seeds=[223011]','seed=237011,scene_seeds=[237011]').replace('ordinary clean-stable ever and end-held count; aligned prefix lanes diagnostic','native clean and end-held across labelled diagnostic arms').replace('Frozen prepared-grasp PPO with segmentation boxes','Frozen latest PPO and isolated reference arm and gripper swaps on paired ordinary resets')
stage=rep(stage,"cfg['id']=W.name;", "cfg['id']=W.name;cfg['transfer_model']=str(main/'artifacts/latest.pt');cfg['transfer_hash']=sha(main/'artifacts/latest.pt');")
a=stage.index("p=W/'research_probe.py'");b=stage.index("(W/'native.py')",a)
stage=stage[:a]+"(W/'research_probe.py').write_bytes(__import__('base64').b64decode("+repr(base64.b64encode(s.encode()).decode())+"))\n"+stage[b:]
compile(stage,'submit','exec')
subprocess.run(['D:/Program Files/Git/usr/bin/ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-p','2222','py@166.111.86.36','/usr/bin/python3 -'],input=stage.encode(),check=True)

