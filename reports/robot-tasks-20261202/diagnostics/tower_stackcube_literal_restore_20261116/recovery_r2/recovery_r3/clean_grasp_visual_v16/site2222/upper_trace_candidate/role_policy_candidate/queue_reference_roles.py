from pathlib import Path
import json,sys,hashlib,fcntl,shutil,os
Q=QUEUE=Path('/data4/py/claude_queue')
JOB='diag_tower_reference_release_roles_1640_2222_20261126'
W=WORK=Path('/data4/py')/JOB
stage=Path('/data4/py/codex_tower_supported_upper_trace_s1_2222_20261125_r1')
D=Path('/data4/py/codex_tower_phase_handoff_s1_2222_20261123_r3')
for filename in ['TRAIN_CONFIG.json','TRAIN_ENV.json','literal_two_placements.py','model_runtime.py','action_domain_training_bridge.py','full_task_factory.py']:
    assert (stage/filename).read_bytes()==(D/filename).read_bytes()
reference_args=json.loads((D/'TRAIN_CONFIG.json').read_bytes())['trainer_args']
assert reference_args['gamma']==reference_args['gae_lambda']==.95 and not (D/'stage_return_discount.py').is_file()
src=json.loads((D/'LONG_SPEC.json').read_bytes())
oldrow=json.loads((D/'row.json').read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
previous=Path('/data4/py')/'eval_tower_stage_matched_upper_1230_2222_20261125'
receipt=json.loads((previous/'artifacts/EVALUATION_RECEIPT.json').read_bytes())
assert receipt['passed'] and receipt['episodes']==128
recipe=json.loads((previous/'recipe.json').read_bytes())
donor=Path(recipe['donor_checkpoint'])
assert sha(donor)==recipe['donor_sha'] and recipe['seeds']==[30003,47281]
official=D/'artifacts/native/evaluation_1640.json'
ev=json.loads(official.read_bytes())
assert ev['episodes']==256 and ev['iteration']==1640 and ev['training_model_step']==1640*12288
cp=D/'artifacts/native/milestone_1640.pt'
recipe.update(iteration=1640,checkpoint=str(cp),weights_sha256=sha(cp),model_digest=ev['model_digest'])
donor=cp
recipe.update(donor_checkpoint=str(cp),donor_sha=sha(cp),donor_model=ev['model_digest'],
              seeds=[215831, 675793, 784331, 359263],modes=['new_upper','release_roles'])
assert not set(recipe['seeds'])&set(src['evaluation_seeds'])
assert not set(recipe['seeds'])&{30003,47281,554063,408791,729134,612047,315914,845162,943281,253709}
spec={**{k:src[k] for k in ('queue','dispatcher_sha256','nonce')},'id':JOB,'checkpoint':str(cp),'checkpoint_sha256':sha(cp)}
files={'long_entry.py':'"""Replay a saved PPO learner from HOME, score each lane, and film an actual episode."""\nfrom pathlib import Path\nimport hashlib\nimport importlib.util\nimport json\nimport os\nimport random\n\nimport gymnasium as gym\nimport imageio.v2 as imageio\nimport numpy as np\nimport sapien\nimport torch\nfrom mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper, Flatten_Multi_RGBDObservationWrapper\nfrom full_task_contract import ENV_ID\nfrom full_task_factory import install\nfrom full_private_bridge import annotate\nfrom lift_geometry import bottom_clearance\nfrom lift_quality import Quality\nfrom model_runtime import load_model_source, tensor_digest\nfrom actor_release_roles import with_release_roles, robot_observation\nfrom physx_readonly_runtime import install as bind_physx\n\nwork = Path(__file__).resolve().parent\nart = work / \'artifacts\'\nspec = json.loads((work/\'recipe.json\').read_bytes())\ntask = Path(spec[\'task\'])\ndiscount_probe = None\nif \'discount_observer\' in spec:\n    path=Path(spec[\'discount_observer\'])\n    assert hashlib.sha256(path.read_bytes()).hexdigest()==spec[\'discount_observer_sha256\']\n    module_spec=importlib.util.spec_from_file_location(\'eval_stage_discount_observer\',path)\n    module=importlib.util.module_from_spec(module_spec)\n    module_spec.loader.exec_module(module)\n    discount_probe=module.LowerSupportDiscount()\nos.environ[\'TOWER4_RESET_AUDIT\'] = str(art/\'resets.jsonl\')\ntorch.set_num_threads(2)\ntorch.backends.cudnn.benchmark = False\ntorch.backends.cuda.matmul.allow_tf32 = False\ntorch.backends.cudnn.allow_tf32 = False\nrandom.seed(1)\nnp.random.seed(1)\ntorch.manual_seed(1)\nbind_physx(sapien.physx, spec[\'physx\'])\nsapien.render.set_imgui_ini_filename(str(work/\'cache/imgui.ini\'))\ninstall(task/\'inputs\')\n\ndef make_env():\n    cfg=json.loads((task/\'TRAIN_ENV.json\').read_bytes())\n    raw=gym.make(ENV_ID,num_envs=32,reconfiguration_freq=1,obs_mode=\'rgb+segmentation\',\n                 render_mode=\'rgb_array\',sim_backend=\'physx_cuda\',control_mode=\'pd_joint_target_delta_pos\',**cfg)\n    env=Flatten_Multi_RGBDObservationWrapper(raw,rgb=True,depth=False,state=True)\n    if isinstance(env.action_space,gym.spaces.Dict):\n        env=FlattenActionSpaceWrapper(env)\n    return env\n\n"""Compare two learned upper-stage policies after the same learned R3 lower placement."""\ndef test_donor_handoff(env,donor,recipient,seed,mode):\n    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)\n    obs,info=env.reset(seed=seed,options={\'reconfigure\':True})\n    u=env.unwrapped\n    info=annotate(u,info)\n    n=32\n    active=torch.ones(n,device=u.device,dtype=torch.bool)\n    end=torch.full((n,),300,device=u.device,dtype=torch.long)\n    success=torch.zeros_like(active)\n    end_base=torch.zeros_like(active)\n    first={k:torch.zeros_like(end) for k in (\'base\',\'grip3\',\'lift10\',\'full20\',\'near25\',\'contact\',\'lost\',\'top\')}\n    runs={k:torch.zeros_like(end) for k in (\'base\',\'grip3\',\'lift10\',\'full20\')}\n    close=torch.full((n,),float(\'inf\'),device=u.device)\n    jaw=torch.zeros(n,device=u.device);sample_count=torch.zeros_like(end)\n    handoff={}\n    assert mode in (\'new_upper\',\'release_roles\')\n    changes=[]\n    geometry=[]\n    initial_home=(obs[\'state\'][:,:7]-obs[\'state\'][:,8:15]).abs().amax(dim=1)\n    assert initial_home.max()<.01\n    home=[hashlib.sha256(f.tobytes()).hexdigest() for f in obs[\'rgb_0\'].cpu().numpy()]\n    start_pose=torch.cat([u.physical_a.pose.raw_pose,u.physical_b.pose.raw_pose,u.cube_c.pose.raw_pose,u.agent.robot.get_qpos()],dim=1).cpu().tolist()\n    frames=[]\n    trace=[]\n    with torch.no_grad():\n        for idx in range(300):\n            tick=idx+1\n            input_obs={k:obs[k] for k in (\'state\',\'rgb_0\')}\n            a=donor.get_action(robot_observation(input_obs),info[\'full_private_state\'],deterministic=True,alpha=0)\n            phase_now=input_obs[\'state\'][:,22]>.5\n            assert torch.equal(phase_now,u._released_lower.ready)\n            b=recipient.get_action(input_obs,info[\'full_private_state\'],deterministic=True,alpha=0) if mode==\'release_roles\' and phase_now.any() else a\n            assert torch.allclose(a[~phase_now],b[~phase_now],rtol=1e-5,atol=5e-6)\n            value=recipient.get_value(input_obs,info[\'full_private_state\']).flatten()\n            after=(first[\'base\']>0) & active\n            switched=(first[\'base\']==idx) & after\n            if switched.any():\n                phys=torch.cat([u.physical_a.pose.raw_pose,u.physical_b.pose.raw_pose,u.cube_c.pose.raw_pose,u.agent.robot.get_qpos(),u.agent.tcp.pose.p,a,b],dim=1)\n                for i in torch.where(switched)[0].tolist():\n                    handoff[i]=dict(t=tick,physical=phys[i].cpu().tolist(),rgb=hashlib.sha256(obs[\'rgb_0\'][i].cpu().numpy().tobytes()).hexdigest())\n            selected=phase_now & (mode==\'release_roles\')\n            changes.append(torch.stack([after,info[\'full_private_state\'][:,28],selected,a[:,7],b[:,7],(a[:,:7]-b[:,:7]).norm(dim=1),phase_now],dim=1).cpu().numpy())\n            action=b\n            if idx%4==0:frames.append(obs[\'rgb_0\'].cpu().numpy().copy())\n            obs,reward,term,trunc,info=env.step(action);info=annotate(u,info)\n            ab=u.scene.get_pairwise_contact_forces(u.physical_a,u.physical_b).norm(dim=-1)>.05\n            ca=u.scene.get_pairwise_contact_forces(u.cube_c,u.physical_a).norm(dim=-1)>.05\n            supported=info[\'phase_current\'] & ab\n            clean=u.agent.is_grasping(u.cube_c) & ~u._compute_contact_mask(u.gripper_links,u.table_scene.table)\n            valid=after & supported;d=(u.agent.tcp.pose.p-u.cube_c.pose.p).norm(dim=-1)\n            target=u._stack_pairs.ca._compute_stack_target_pos()\n            err=u.cube_c.pose.p-target\n            table=u._compute_contact_mask(u.gripper_links,u.table_scene.table)\n            geometry.append(torch.stack([active,after,supported,clean,bottom_clearance(u.cube_c.pose,.015),\n                            err[:,:2].norm(dim=1),err[:,2],info[\'ca_current\'],ca,info[\'good_current\'],\n                            info[\'success\'],table,u._compute_contact_mask(u.gripper_links,u.physical_a),\n                            u._compute_contact_mask(u.gripper_links,u.physical_b),u.agent.is_grasping(u.physical_a)&~table,bottom_clearance(u.physical_a.pose,.02)],dim=1).cpu().numpy())\n            trace.append(torch.stack([active,after,reward,value,supported,d,clean,term,trunc,action[:,7]],dim=1).cpu().numpy())\n            close=torch.where(valid,torch.minimum(close,d),close)\n            near=valid & (d<=.025);jaw+=action[:,7]*near.float();sample_count+=near.long()\n            flags=dict(base=active & supported,grip3=valid & clean,lift10=valid & clean & (bottom_clearance(u.cube_c.pose,.015)>.04),full20=valid & ca & info[\'good_current\'])\n            for k,threshold in [(\'base\',10),(\'grip3\',3),(\'lift10\',10),(\'full20\',20)]:\n                runs[k]=torch.where(flags[k],runs[k]+1,0)\n                first[k]=torch.where((first[k]==0) & (runs[k]>=threshold),tick,first[k])\n            for k,ok in [(\'near25\',near),(\'contact\',valid & u._compute_contact_mask(u.gripper_links,u.cube_c)),(\'lost\',after & ~info[\'ab_current\']),(\'top\',valid & clean & info[\'ca_current\'])]:\n                first[k]=torch.where((first[k]==0) & ok,tick,first[k])\n            done=active & (term.bool() | trunc.bool() | (tick==300))\n            end_base[done]=supported[done]\n            end[done]=tick;success[done]=info[\'success\'].bool()[done];active &= ~done\n            if not active.any():break\n    with torch.no_grad():\n        final_value=recipient.get_value({k:obs[k] for k in (\'state\',\'rgb_0\')},info[\'full_private_state\']).flatten().cpu().numpy()\n    trace_file=art/(\'credit_%s_%d.npz\'%(mode,seed))\n    np.savez_compressed(trace_file,values=np.stack(trace),final_value=final_value,\n                        fields=[\'active\',\'upper_actor\',\'reward\',\'value\',\'supported\',\'distance\',\'green_grasp\',\'term\',\'trunc\',\'jaw\'])\n    audit=art/(\'role_inputs_%s_%d.npz\'%(mode,seed))\n    np.savez_compressed(audit,values=np.stack(changes),fields=[\'after\',\'phase_orig\',\'select_roles\',\'jaw_before\',\'jaw_after\',\'arm_delta\',\'recorded_ready\'])\n    physics=art/(\'geometry_%s_%d.npz\'%(mode,seed))\n    np.savez_compressed(physics,values=np.stack(geometry),fields=[\'active\',\'after\',\'supported\',\'clean_green\',\n        \'green_bottom\',\'target_xy\',\'target_z\',\'top_pose\',\'top_load\',\'good\',\'success\',\'finger_table\',\'finger_red\',\'finger_blue\',\'red_clean\',\'red_bottom\'])\n    rows=[]\n    for i in range(n):\n        rows.append(dict(lane=i,first={k:int(v[i]) for k,v in first.items()},end=int(end[i]),success=bool(success[i]),\n            min_mm=float(1000*close[i]) if torch.isfinite(close[i]) else None,\n            near_jaw=float(jaw[i]/sample_count[i]) if sample_count[i] else None,\n            end_base=bool(end_base[i]),handoff=handoff.get(i)))\n    lane=max(range(n),key=lambda i:(bool(success[i]),bool(first[\'full20\'][i]),bool(first[\'top\'][i]),bool(first[\'lift10\'][i]),bool(first[\'grip3\'][i]),bool(first[\'contact\'][i]),bool(first[\'near25\'][i]),bool(first[\'base\'][i]),-i))\n    clip=art/(\'%s_%d_lane%02d.mp4\'%(mode,seed,lane))\n    with imageio.get_writer(str(clip),fps=5,codec=\'libx264\',quality=8) as movie:\n        for j,f in enumerate(frames):\n            if 4*j<end[lane]:movie.append_data(f[lane])\n    return dict(geometry=physics.name,geometry_sha=hashlib.sha256(physics.read_bytes()).hexdigest(),max_home_error=float(initial_home.max()),role_trace=audit.name,role_sha=hashlib.sha256(audit.read_bytes()).hexdigest(),trace=trace_file.name,trace_sha=hashlib.sha256(trace_file.read_bytes()).hexdigest(),seed=seed,mode=mode,episodes=32,success=int(success.sum()),initial=home,initial_pose=start_pose,rows=rows,lane=lane,clip=clip.name,clip_sha=hashlib.sha256(clip.read_bytes()).hexdigest())\n\nenv=make_env()\ntry:\n    obs,_=env.reset(seed=1)\n    net=load_model_source().Agent(\'softmax\',.2,env,robot_observation({k:obs[k] for k in (\'rgb_0\',\'state\')}),\'4\',10,5,\n        env.unwrapped.device,0,30,1,1,critic_use_pi=1,roi_keys=(\'gripper\',\'cube_a\',\'cube_b\',\'cube_c\')).to(env.unwrapped.device)\n    path=Path(spec[\'checkpoint\'])\n    assert hashlib.sha256(path.read_bytes()).hexdigest()==spec[\'weights_sha256\']\n    cp=torch.load(path,map_location=\'cpu\',weights_only=False)\n    assert cp[\'model_step\']==spec[\'iteration\']*12288\n    net.load_state_dict(cp[\'agent\'],strict=True)\n    del cp\n    net.eval()\n    assert tensor_digest(net.state_dict())==spec[\'model_digest\'] and net.uses_phase_handoff\n    donor=net\n    cls=with_release_roles(load_model_source().Agent)\n    wrapped=cls(\'softmax\',.2,env,{k:obs[k] for k in (\'rgb_0\',\'state\')},\'4\',10,5,\n        env.unwrapped.device,0,30,1,1,critic_use_pi=1,roi_keys=(\'gripper\',\'cube_a\',\'cube_b\',\'cube_c\')).to(env.unwrapped.device)\n    wrapped.load_state_dict(net.state_dict(),strict=True)\n    wrapped.eval()\n    assert tensor_digest(wrapped.state_dict())==spec[\'model_digest\']\n    report=dict(action_std=net.actor_logstd.detach().exp().flatten().cpu().tolist(),donor_model=spec[\'donor_model\'],model=spec[\'model_digest\'],iteration=spec[\'iteration\'],train_steps=0,optimizer_updates=0,scenes=[])\n    for seed in spec[\'seeds\']:\n        for mode in spec[\'modes\']:\n            scene=test_donor_handoff(env,donor,wrapped,seed,mode)\n            report[\'scenes\'].append(scene)\n            temp=art/\'REPORT.pending\'\n            temp.write_text(json.dumps(report,allow_nan=False))\n            temp.replace(art/\'REPORT.json\')\n    assert tensor_digest(donor.state_dict())==tensor_digest(wrapped.state_dict())==spec[\'donor_model\']\n    assert tensor_digest(net.state_dict())==spec[\'model_digest\']\n    (art/\'SIM_RESULT_VERIFIED.json\').write_text(json.dumps(dict(seeds=spec[\'seeds\'],weights_unchanged=True)))\nfinally:\n    env.close()\n    torch.cuda.synchronize()\n(art/\'TEARDOWN_READY.json\').write_text(json.dumps(dict(done=True)))\nos._exit(0)\n','site_entry.py':(D/'site_entry.py').read_text()}
verified_dir=Path('/data4/py/diag_tower_verify_release_roles_1640_2222_20261126')
assert sha(D/'full_task_factory.py')=='fc196b155202598db4357a476ce53108948eab9e140b38312966d14670ad5a7a'
for name,digest in {'actor_target_roles.py': '7fc52cb1eb71a0d0b31e38cc098216ba6edcb3f15e737cb8caa8426fc8054d31', 'actor_release_roles.py': '54e102341eed2dd20951ec62a0d5eaa0e87747c88cabc60af0446f822d0ff2ae', 'release_history.py': 'b19f071c538e4f4cf0004d5f9a304e15976078afe2593e37fbdaa73b839d804f', 'full_task_factory.py': 'd58b6bb000e563cd47cccb80eab39f83372ad689e9aae9314b1afbd9bc4bafdf'}.items():
    path=verified_dir/name
    assert sha(path)==digest
    files[name]=path.read_text()
(W/'inputs').mkdir(parents=True,exist_ok=True)
original_tower=D/'inputs/tower4_env.py'
local_tower=W/'inputs/tower4_env.py'
if not local_tower.exists():shutil.copyfile(original_tower,local_tower)
assert sha(original_tower)==sha(local_tower) and not os.path.samefile(original_tower,local_tower)
files.update({'recipe.json':json.dumps(recipe),'LONG_SPEC.json':json.dumps(spec)})
for name in ('artifacts','cache','tmp'): (W/name).mkdir(parents=True,exist_ok=True)
for name,content in files.items():
    if name.endswith('.py'): compile(content,name,'exec')
    f=W/name
    if f.exists(): assert f.read_text()==content,name
    else: f.write_text(content)
env={k:v.replace(str(D),str(W)) for k,v in oldrow['env'].items() if not k.startswith('STACK')}
env['PYTHONPATH']=str(W)+':'+str(D)+':'+oldrow['env']['PYTHONPATH']
for k,v in env.items():
    if v.startswith(str(W)+'/') and ':' not in v:(Path(v)).mkdir(parents=True,exist_ok=True)
pins={k:sha(W/k) for k in files}
pins[str(local_tower)]=sha(original_tower)
for n,h in json.loads((D/'SOURCE_SHA256.json').read_bytes()).items():
    if n.endswith('.py') or n in ('TRAIN_ENV.json','reference/RUNTIME_REWARD_PROVENANCE.json'):
        assert sha(D/n)==h,n
        pins[str(D/n)]=h
pins[str(official)]=sha(official)
pins[str(cp)]=sha(cp)
pins[str(donor)]=recipe['donor_sha']
pins[str(previous/'recipe.json')]=sha(previous/'recipe.json')
row={k:oldrow[k] for k in ('priority','priority_tier_requested','require_empty_gpu','validated_rebuilds','guard_retry','automatic_retry','evaluation_peak_covered','dependencies')}
row.update(id=JOB,status='queued',workdir=str(W),kind='physical-feasibility-diagnostic',task='Tower',task_version='Tower-qualified-upper-trace',method='Use the equal-step original short-horizon reference. From HOME, compare the native PPO policy with the same actor using the ten-control release history emitted by the real environment and stored beside each observation on four newly declared seeds.',seed=215831,deterministic=True,training_job=False,allowed_gpus=[1,3,4,5,6,7],preferred_gpu=3,training_steps=0,optimizer_steps=0,evaluation_episodes=256,max_runtime_seconds=3600,measured_peak_mib=7501,transfer_manifest=pins,command=[oldrow['command'][0],'-B','-u',str(W/'site_entry.py')],env=env,log=str(W/'artifacts/native.log'),supervisor_log=str(W/'artifacts/supervisor.log'))
sys.path.insert(0,str(Q))
import ops14c_dispatcher as dispatcher
assert dispatcher.verified(row)
status = 'occupied'
picked = None
visible = []
with (QUEUE / 'queue.lock').open('a') as lock, (Path(dispatcher.C['lease_root']) / '.unified_queue_allocation.lock').open('a') as allocation:
    fcntl.flock(lock, fcntl.LOCK_EX)
    fcntl.flock(allocation, fcntl.LOCK_EX)
    queue_file = QUEUE / 'queue.jsonl'
    raw = queue_file.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    own = [item for item in rows if item.get('id') == JOB]
    if own:
        status = own[-1].get('status', 'queued')
        picked = own[-1].get('gpu', own[-1].get('preferred_gpu'))
    elif dispatcher.storage_ok() and shutil.disk_usage(str(WORK)).free > 400_000_000:
        assert not (WORK / 'GUARD_CLAIM.json').exists()
        assert not (QUEUE / (JOB + '.launch.json')).exists()
        for gpu in row['allowed_gpus']:
            query = ['nvidia-smi', '--id=' + str(gpu)]
            values = dispatcher.command(query + ['--query-gpu=uuid,memory.total,memory.used,memory.free,utilization.gpu', '--format=csv,noheader,nounits']).split(',')
            uuid, total, used, free, util = [value.strip() for value in values]
            total, used, free, util = map(int, (total, used, free, util))
            if used > 2048 or util > 10 or dispatcher.active_leases(gpu, uuid):
                continue
            if dispatcher.command(query + ['--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
                continue
            if not dispatcher.admission(dict(row), gpu, uuid, total, free, [])[0]:
                continue
            visible.append(gpu)
        if visible:
            picked = visible[0]
            row.update(preferred_gpu=picked, allowed_gpus=[picked], status='queued', hold_reason='')
            assert raw.endswith(b'\n')
            temp = QUEUE / (JOB + '.enqueue.tmp')
            temp.write_bytes(raw + json.dumps(row, sort_keys=True).encode() + b'\n')
            os.replace(temp, queue_file)
            status = 'queued'

print(json.dumps({'id': JOB, 'result': status, 'priority': 90, 'site': '2222', 'gpu': picked, 'eligible': visible}))
