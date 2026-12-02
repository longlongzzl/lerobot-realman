PAYLOAD={"pa_pick_home_mesh.py": "\"\"\"Pick physical carry reward adapted to the PA collision geometry.\"\"\"\nfrom functools import lru_cache\nfrom pathlib import Path\n\nimport numpy as np\nimport torch\n\nfrom pick_home_budget import holding_adjustment\nfrom pick_dense_episode import dense_held_home\nfrom pick_home_counter import CarryHomeTracker\n\n\n@lru_cache(maxsize=512)\ndef vertices(filename):\n    with Path(filename).open() as stream:\n        points = [line.split()[1:4] for line in stream if line.startswith(\"v \")]\n    points = np.asarray(points, dtype=np.float32)\n    if not len(points) or not np.isfinite(points).all():\n        raise ValueError(f\"Invalid collision vertices in {filename}\")\n    return points\n\n\ndef mesh_bottom(env):\n    # Shapes and scales are fixed between scene reconfigurations.\n    if getattr(env, \"_bottom_actor\", None) is not env.cube:\n        from pick_anything import parent\n        arrays = [vertices(str(parent.VISDEX_URDF_ROOT / str(model) / \"collision_model_vhacd.obj\"))\n                  for model in env.visdex_model_ids]\n        packed = np.stack([np.pad(a, ((0, max(map(len, arrays)) - len(a)), (0, 0)), mode=\"edge\")\n                           for a in arrays])\n        env._bottom_points = torch.as_tensor(packed, device=env.device) * env.visdex_scales[:, None, None]\n        env._bottom_actor = env.cube\n    pose = env.cube.pose\n    w, x, y, z = pose.q.unbind(-1)\n    axis = torch.stack([2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], dim=-1)\n    local_min = torch.bmm(env._bottom_points, axis.unsqueeze(-1)).squeeze(-1).amin(-1)\n    return pose.p[:, 2] + local_min - env.dr_table_height\n\n\ndef install(task):\n    base_evaluate = task.evaluate\n    base_reward = task.compute_dense_reward\n    base_reset = task._initialize_episode\n    base_extra = task._get_obs_extra\n\n    def reset(env, indices, options):\n        base_reset(env, indices, options)\n        if not hasattr(env, \"_pick_tracker\"):\n            env._pick_tracker = CarryHomeTracker(env.num_envs, env.device)\n            env._pick_qhome = env.initial_arm_qpos.clone()\n            env._pick_pending = torch.ones_like(env._elapsed_steps, dtype=torch.bool)\n        env._pick_pending[indices] = True\n        env._pick_tracker.reset(indices)\n\n    def evaluate(env):\n        info = base_evaluate(env)\n        q = env.agent.robot.get_qpos()[:, :7]\n        env._pick_qhome.copy_(torch.where(env._pick_pending[:, None], q, env._pick_qhome))\n        env._pick_pending.zero_()\n        d = (q - env._pick_qhome).norm(dim=-1)\n        info.update(home_error_l2=d, home_stable_grasp=(info[\"grasp_bilateral_contact\"] &\n                    (info[\"grasp_hold_steps\"] >= 3) & ~info[\"touching_table\"]))\n        delta, bottom, air, credit = holding_adjustment(env, info, info[\"home_height\"], .5)\n        speed = env.agent.robot.get_qvel()[:, :7].abs().amax(-1)\n        settled = air & (bottom > .04) & (env._events.lift_steps >= 10) & (d < .20) & (speed < .20)\n        current, ever, event = env._pick_tracker.update(env._elapsed_steps, settled)\n        home = dense_held_home(air, bottom, d) + torch.where(air, 6*credit, 0.) + current.float() + 8*event.float()\n        info.update(pick_home_raw=home, pick_delta_raw=delta, pick_air=air, pick_bottom=bottom,\n                    pick_home_current=current, pick_home_ever=ever, success=current)\n        return info\n\n    def extra(env, info):\n        obs = base_extra(env, info)\n        obs[\"dist_to_rest_qpos\"] = env._get_arm_target_qpos() - env._pick_qhome\n        return obs\n\n    def reward(env, obs, action, info):\n        return base_reward(env, obs, action, info) + info[\"pick_home_raw\"] + info[\"pick_delta_raw\"]\n\n    task._initialize_episode = reset\n    task.evaluate = evaluate\n    task._get_obs_extra = extra\n    task.compute_dense_reward = reward\n    return reward\n\n", "pick_home_counter.py": "\"\"\"Physical grasp, lift and single-episode held HOME reward.\"\"\"\nimport torch\n\n\nclass CarryHomeTracker:\n    def __init__(self,n,device):\n        self.last=torch.full((n,),-1,device=device,dtype=torch.long)\n        self.count=torch.zeros_like(self.last)\n        self.ever=self.count.bool()\n        self.event=self.count.bool()\n\n    def reset(self,indices):\n        self.last[indices]=-1\n        self.count[indices]=0\n        self.ever[indices]=False\n        self.event[indices]=False\n\n    def update(self,tick,valid):\n        fresh=tick>self.last\n        previous=torch.where(tick==self.last+1,self.count,0)\n        count=torch.where(valid,previous+1,0)\n        self.count=torch.where(fresh,count,self.count)\n        first=(self.count>=10)&~self.ever\n        self.event=torch.where(fresh,first,self.event)\n        self.ever|=first\n        self.last=torch.where(fresh,tick,self.last)\n        return self.count>=10,self.ever.clone(),self.event.clone()\n\n\ndef home_bonus(pair_stable, height, arm_error_mean, first_home):\n    \"\"\"A small direction signal starts at stable grasp and grows with clearance.\"\"\"\n    height_fraction=(torch.nan_to_num(height,nan=0.)/.04).clamp(0,1)\n    quality=torch.exp(-2*torch.nan_to_num(arm_error_mean,nan=100.))\n    carrying=6*(.1+.9*height_fraction)*quality\n    return torch.where(pair_stable,carrying+8*first_home.float(),torch.zeros_like(carrying))\n", "pick_dense_episode.py": "\"\"\"Sustained historical reference reward, with the present episode HOME target.\"\"\"\nimport torch\n\n\ndef dense_held_home(stable, height, error_l2):\n    eligible = stable & (height > .001) & torch.isfinite(error_l2)\n    error = torch.nan_to_num(error_l2, nan=100., posinf=100., neginf=100.)\n    return torch.where(eligible, 6. * torch.exp(-error), 0.)\n", "pick_home_budget.py": "\"\"\"Reallocate the post-grasp lift budget using physical clearance and measured joint error.\"\"\"\nimport torch\n\n\ndef holding_adjustment(env, info, nominal_height, alpha):\n    from pa_pick_home_mesh import mesh_bottom\n    bottom = mesh_bottom(env)\n    force = env.scene.get_pairwise_contact_forces(env.cube, env.table_scene.table)\n    unsupported = force.norm(dim=-1) < 0.05\n    stable = info[\"home_stable_grasp\"]  # Current bilateral, hold_steps >= 3, hand clear of table.\n    distance = info[\"home_error_l2\"]\n    current_air = stable & unsupported & torch.isfinite(bottom) & torch.isfinite(distance)\n    proximity = ((3.0 - distance) / (3.0 - 0.20)).clamp(0, 1)\n    clearance = (bottom / 0.04).clamp(0, 1)\n    air_credit = torch.where(current_air, clearance * proximity, 0.0)\n\n    nominal_lift = (nominal_height / 0.04).clamp(0, 1)\n    nominal_credit = torch.where(info[\"grasp_bilateral_contact\"], nominal_lift, 0.0)\n    delta = (3.0 * alpha) * (air_credit - nominal_credit)\n    airborne = current_air & (bottom > .001)\n    return torch.where(info[\"grasp_ever\"], delta, 0.0), bottom, airborne, air_credit\n"}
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


