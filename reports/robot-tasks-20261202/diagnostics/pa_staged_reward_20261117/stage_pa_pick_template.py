from pathlib import Path
import json,shutil,hashlib,fcntl,sys,subprocess,os
base=Path('/data-training/zz/claude_robot_rl/out')
old=base/'pa_closed20_du_resume_20261201_r1'
w=base/'pa_cp2262_pickhome_scratch_20261201_r1'
w.mkdir(exist_ok=True)
assert not (w/'artifacts/ONCE.json').exists()
for name in ['artifacts','tmp']: (w/name).mkdir(exist_ok=True)
if not (w/'runtime').exists(): (w/'runtime').symlink_to(old/'runtime',target_is_directory=True)
for p in old.glob('*.py'):shutil.copyfile(p,w/p.name)
for name,source in PAYLOAD.items():(w/name).write_text(source)
read=lambda p:json.loads(p.read_text())
write=lambda p,d:p.write_text(json.dumps(d,indent=2))
def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
s=(w/'train.py').read_text()
s=replace(s,' environment_dense_reward=hm.reward_with_held_lift_bonus',' from pa_pick_home_mesh import install\n environment_dense_reward=install(hm.E)')
s=replace(s,"reward_error=float((out[1]-expected_raw/6.).abs().max())","expected_raw=expected_raw+out[4]['pick_home_raw']+out[4]['pick_delta_raw']\n  reward_error=float((out[1]-expected_raw/6.).abs().max())")
s=replace(s,"  attempt_observation_frames.append(grasp_frame(out[4],grip.qpos))","""  attempt_observation_frames.append(grasp_frame(out[4],grip.qpos))
  carry_frames.append(torch.stack([out[4][k].float() for k in carry_keys],dim=1).detach().cpu())""")
s=replace(s,' attempt_observation_frames=[]',""" attempt_observation_frames=[]
 carry_keys=['home_error_l2','pick_bottom','pick_air','pick_home_raw','pick_delta_raw','pick_home_current','pick_home_ever']
 carry_frames=[]""")
s=replace(s,'  attempt_observation_frames.clear()',"""  carry_frames.clear()
  assert torch.allclose(u._pick_qhome,u.agent.robot.get_qpos()[:,:7],atol=2e-5,rtol=0)
  attempt_observation_frames.clear()""")
s=replace(s,"    for ix,lane in enumerate(lanes):","""    trace=torch.stack(carry_frames)
    torch.save(dict(columns=carry_keys,carry=trace,attempts=torch.stack(attempt_observation_frames),q_home=u._pick_qhome.cpu()),W/('trace_%05d_%d.pt'%(iteration,seed)))
    for ix,lane in enumerate(lanes):
     lane.update(home_end=bool(trace[-1,ix,5]),home_ever=bool(trace[-1,ix,6]),carry_frames=int(trace[:,ix,2].sum()))""")
s=replace(s,'   stats=summarize_attempts(cases)',"   stats=summarize_attempts(cases)\n   stats.update({key:sum(c[key] for c in cases) for key in ('home_end','home_ever','carry_frames')})")
a=s.index(" resume=real_torch_load");b=s.index(" for iteration in range(first_iteration",a)
s=s[:a]+" assert not loads and budget.read()['training_completed']==0\n first_iteration=1\n"+s[b:]
s=replace(s,'best=(-1,-1,-1,-1)','best=(-1,-1,-1,-1,-1)')
s=replace(s,"rank=(stats['ever_grasp'],","rank=(stats['home_end'],stats['ever_grasp'],")
s=replace(s,"  with (W/'health.jsonl').open", """  trace=torch.stack(carry_frames)
  health.update(physical_carry_frames=int(trace[:,:,2].sum()),pick_home_raw_sum=float(trace[:,:,3].sum()),
                home_end=int(trace[-1,:,5].sum()),near_15mm_frames=near_frames,table_frames=table_frames,
                min_distance_m=minimum_distance,object_contact_frames=protected_contact_frames)
  with (W/'health.jsonl').open""")
compile(s,'train.py','exec');(w/'train.py').write_text(s)
c=read(old/'CONTRACT.json');c.update(reward_version='CP2262_v8_plus_Pick_formal_scratch_liftshare',initial_weights=None,pick_reference='ours_pick_liftshare_physical_home_scratch_7009_20261201_r1',home_observation='arm target minus measured episode HOME',physical_clearance='scaled rotated collision-mesh minimum minus per-episode table height')
write(w/'CONTRACT.json',c)
budget=read(old/'BUDGET.json')
for k in budget:
    if k.endswith(('_attempted','_completed')):budget[k]=0
budget['phase']='fresh';write(w/'BUDGET.json',budget)
env={k:v.replace(str(old),str(w)) for k,v in read(old/'ENV.json').items()};write(w/'ENV.json',env)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pins={name:sha(w/name) for name in read(old/'INPUT_PINS.json') if name not in ('source.pt','INPUT_PINS.json')}
pins.update({name:sha(w/name) for name in PAYLOAD});write(w/'INPUT_PINS.json',pins)
print(json.dumps(dict(root=str(w),pins=len(pins),source_checkpoint=(w/'source.pt').exists(),steps=c['training_steps'])))


