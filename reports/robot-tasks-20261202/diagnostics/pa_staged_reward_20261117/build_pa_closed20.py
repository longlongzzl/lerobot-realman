from pathlib import Path
import json,base64,zlib
r=Path.cwd();d=r.parents[1]/'tmp'/'pa_fresh50m_zz'
s=(d/'train.py').read_text(encoding='utf8')
s=s.replace(' from pa_simple_grasp_reward import environment_dense_reward\n hm.E.compute_dense_reward=environment_dense_reward',' environment_dense_reward=hm.reward_with_held_lift_bonus')
s=s.replace(' from grip_hold_credit import policy_advantage',' from grip_root_hold_credit import opening_target_cost,policy_advantage')
s=s.replace(' def step(a,kind):',' last_info=None\n def step(a,kind):\n  nonlocal last_info')
s=s.replace('  budget.before(kind,n);out=',"  preheld=last_info['home_reward_hold'].bool().clone();q_grip=grip.qpos.clone()\n  budget.before(kind,n);out=")
a=s.index('  assert torch.equal(u.simple_reward_tick');b=s.index("  reward_binding['controls']",a)
s=s[:a]+"""  effective=u.staged_reward_components
  expected_raw=effective['acquisition']-effective['reach_removed']+sum(u.home_reward_terms.values())
  reward_error=float((out[1]-expected_raw/6.).abs().max())
  assert reward_error<2e-5 and all(bool((x==0).all()) for x in u.home_reward_terms.values())
  out[1]=out[1]+opening_target_cost(preheld,q_grip,grip._target_qpos)/6.
  last_info=out[4]
"""+s[b:]
s=s.replace(" def reset(seed,reconfigure,tag):",""" scenes=0
 closed_ids=[]
 def reset(seed,reconfigure,tag):
  nonlocal scenes,closed_ids,last_info
  closed_ids=[]
  if tag=='train':
   quota=(scenes+n)//5-scenes//5
   closed_ids=random.Random(192208+seed).sample(range(n),quota)
   scenes+=n
  u.closed_start_lanes=closed_ids""")
s=s.replace('  attempt_observation_frames.clear()',"""  jaws=u.agent.controller.controllers['gripper'].qpos
  expected=torch.zeros_like(jaws)
  expected[closed_ids]=.91
  assert torch.allclose(jaws,expected,atol=.02),('jaw reset',closed_ids,jaws)
  assert torch.allclose(o['state'][:,[7,22]],expected,atol=.02)
  last_info=i
  if tag=='train':
   save('RESET.json',dict(training_scenes=scenes,closed_total=scenes//5,seed=seed,closed_lanes=closed_ids,jaws=jaws.detach().cpu().tolist()))
  attempt_observation_frames.clear()""")
s=s.replace('   simple_reward_rows.append(u.simple_reward_inputs.cpu())','')
a=s.index('  lift_event_count=');b=s.index('  rs=torch.stack',a);s=s[:a]+s[b:]
s=s.replace('  summarized=summarize_attempts(retry_lanes)',"""  summarized=summarize_attempts(retry_lanes)
  jaw_history=torch.stack(attempt_observation_frames)[:,:,-2:]
  open_seen=(jaw_history[:,closed_ids].amax(-1)<.68).any(0)
  natural=[lane for ix,lane in enumerate(retry_lanes) if ix not in closed_ids]
  # A closed reset is never credited as a failed attempt in this metric.
  natural_retry=summarize_attempts(natural)
  closed_stats=dict(episodes=len(closed_ids),opened=int(open_seen.sum()),grasp=sum(retry_lanes[ix]['ever_grasp'] for ix in closed_ids))""")
s=s.replace('training_metrics=summarized,','training_metrics=summarized,natural_start_metrics=natural_retry,closed_start_metrics=closed_stats,')
s=s.replace(' best=(-1,-1,-1)',' best=(-1,-1,-1,-1)').replace("rank=(stats['ever_lift'],","rank=(stats['ever_grasp'],stats['ever_lift'],")
compile(s,'train.py','exec')
payload={k:base64.b64encode(zlib.compress(v.encode())).decode() for k,v in {'train.py':s,'pa_grasp_attempts.py':(d/'pa_grasp_attempts.py').read_text(),'pa_grasp_training.py':(d/'pa_grasp_training.py').read_text()}.items()}
(r/'pa_closed20_payload.json').write_text(json.dumps(payload))

