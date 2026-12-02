from pathlib import Path
import json,sys,hashlib,fcntl,shutil,os
Q=QUEUE=Path('/data4/py/claude_queue')
JOB='diag_tower_held_goal_response_1640_2222_20261126'
W=WORK=Path('/data4/py')/JOB
D=Path('/data4/py/codex_tower_released_stack_roles_ref095_s1_2222_20261126_r1')
previous=Path('/data4/py/eval_tower_ref_roles_1640_fixed_2222_20261126')
src=json.loads((D/'LONG_SPEC.json').read_bytes())
oldrow=json.loads((D/'row.json').read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
receipt=json.loads((previous/'artifacts/EVALUATION_RECEIPT.json').read_bytes())
assert receipt['passed'] and receipt['episodes']==256 and receipt['optimizer_steps']==receipt['training_steps']==0
recipe=json.loads((previous/'recipe.json').read_bytes())
official=D/'artifacts/native/evaluation_1640.json'
ev=json.loads(official.read_bytes())
cp=Path(recipe['checkpoint'])
assert ev['iteration']==1640 and ev['model_digest']==recipe['model_digest'] and sha(cp)==recipe['weights_sha256']
assert Path(recipe['task'])==D and oldrow['require_empty_gpu'] and src['ppo_gamma']==.95
recipe.update(seeds=[30001,30002,30003,30004],target_translation_m=.03,conditions=[-1,1])
spec={**{k:src[k] for k in ('queue','dispatcher_sha256','nonce')},'id':JOB,'checkpoint':str(cp),'checkpoint_sha256':sha(cp)}
files={'long_entry.py':'"""Replay a saved PPO learner from HOME, score each lane, and film an actual episode."""\nfrom pathlib import Path\nimport hashlib\nimport importlib.util\nimport json\nimport os\nimport random\n\nimport gymnasium as gym\nimport imageio.v2 as imageio\nimport numpy as np\nimport sapien\nimport torch\nfrom mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper, Flatten_Multi_RGBDObservationWrapper\nfrom full_task_contract import ENV_ID\nfrom full_task_factory import install\nfrom full_private_bridge import annotate\nfrom lift_geometry import bottom_clearance\nfrom lift_quality import Quality\nfrom model_runtime import load_model_source, tensor_digest\nfrom physx_readonly_runtime import install as bind_physx\n\nwork = Path(__file__).resolve().parent\nart = work / \'artifacts\'\nspec = json.loads((work/\'recipe.json\').read_bytes())\ntask = Path(spec[\'task\'])\ndiscount_probe = None\nif \'discount_observer\' in spec:\n    path=Path(spec[\'discount_observer\'])\n    assert hashlib.sha256(path.read_bytes()).hexdigest()==spec[\'discount_observer_sha256\']\n    module_spec=importlib.util.spec_from_file_location(\'eval_stage_discount_observer\',path)\n    module=importlib.util.module_from_spec(module_spec)\n    module_spec.loader.exec_module(module)\n    discount_probe=module.LowerSupportDiscount()\nos.environ[\'TOWER4_RESET_AUDIT\'] = str(art/\'resets.jsonl\')\ntorch.set_num_threads(2)\ntorch.backends.cudnn.benchmark = False\ntorch.backends.cuda.matmul.allow_tf32 = False\ntorch.backends.cudnn.allow_tf32 = False\nrandom.seed(1)\nnp.random.seed(1)\ntorch.manual_seed(1)\nbind_physx(sapien.physx, spec[\'physx\'])\nsapien.render.set_imgui_ini_filename(str(work/\'cache/imgui.ini\'))\ninstall(task/\'inputs\')\n\ndef make_env():\n    cfg=json.loads((task/\'TRAIN_ENV.json\').read_bytes())\n    raw=gym.make(ENV_ID,num_envs=32,reconfiguration_freq=1,obs_mode=\'rgb+segmentation\',\n                 render_mode=\'rgb_array\',sim_backend=\'physx_cuda\',control_mode=\'pd_joint_target_delta_pos\',**cfg)\n    env=Flatten_Multi_RGBDObservationWrapper(raw,rgb=True,depth=False,state=True)\n    if isinstance(env.action_space,gym.spaces.Dict):\n        env=FlattenActionSpaceWrapper(env)\n    return env\n\nfrom mani_skill.utils.structs.pose import Pose\nfrom actor_target_roles import target_role_pixels\n\n\ndef rng_state():\n    return random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all()\n\n\ndef restore(state):\n    random.setstate(state[0])\n    np.random.set_state(state[1])\n    torch.set_rng_state(state[2])\n    torch.cuda.set_rng_state_all(state[3])\n\n\ndef rollout(env,net,seed,sign):\n    torch.manual_seed(seed)\n    obs,info=env.reset(seed=seed,options={\'reconfigure\':True})\n    u=env.unwrapped\n    info=annotate(u,info)\n    red,blue,green=u.physical_a,u.physical_b,u.cube_c\n    dev=u.device\n    assert (obs[\'state\'][:,:7]-obs[\'state\'][:,8:15]).abs().max()<.01 and not obs[\'state\'][:,22].any()\n    head=net.feature_net.extractors[\'rgb_0\'].roi_predictor\n    arm=u.agent.tcp\n    active=torch.ones(32,dtype=torch.bool,device=dev)\n    fork=torch.zeros(32,dtype=torch.long,device=dev)\n    streak=torch.zeros_like(fork)\n    poses=lambda:torch.cat([o.pose.raw_pose for o in (red,blue,green,arm)],dim=1)\n    initial=poses().clone()\n    start_rgb=[hashlib.sha256(x.tobytes()).hexdigest() for x in obs[\'rgb_0\'].cpu().numpy()]\n    records={}\n    trace=[]\n    previous_supported=torch.zeros_like(active)\n    with torch.no_grad():\n        for t in range(1,301):\n            rgb=obs[\'rgb_0\']\n            action=net.get_action({\'state\':obs[\'state\'],\'rgb_0\':rgb},info[\'full_private_state\'],deterministic=True,alpha=0.)\n            post=(fork>0)&(fork==t-1)\n            if post.any():\n                ids=torch.where(post)[0]\n                image=target_role_pixels(rgb[ids],head.last_pred_bboxes_float[ids],head.last_vis[ids])\n                head(image.permute(0,3,1,2).float()/255.)\n                vis=head.last_vis[:,2]\n                box=head.last_pred_bboxes_float[:,2]/vis.clamp_min(.05)[:,None]\n                centers=(box[:,:2]+box[:,2:])*.5\n                for j,i in enumerate(ids.tolist()):\n                    records[i].update(image_after=hashlib.sha256(rgb[i].cpu().numpy().tobytes()).hexdigest(),\n                                      support_yx=centers[j].tolist(),support_visibility=float(vis[j]))\n            can=active&(fork==0)&(streak>=10)&(t<=264)&previous_supported\n            if can.any():\n                delta=green.pose.p[:,:2]-red.pose.p[:,:2]\n                distance=delta.norm(dim=1)\n                axis=torch.stack([-delta[:,1],delta[:,0]],dim=1)/distance.clamp_min(.001)[:,None]\n                permitted=can&(distance>.07)&(red.linear_velocity.norm(dim=1)<.02)&(blue.linear_velocity.norm(dim=1)<.02)\n                for sign_check in (-1,1):\n                    for body in (red,blue):\n                        proposed=body.pose.p[:,:2]+sign_check*.03*axis\n                        permitted &= (proposed[:,0]>.145)&(proposed[:,0]<.355)&(proposed[:,1]>-.055)&(proposed[:,1]<.155)\n                        permitted &= ((arm.pose.p[:,:2]-proposed).norm(dim=1)>.075)|(arm.pose.p[:,2]>.15)\n                        permitted &= (green.pose.p[:,:2]-proposed).norm(dim=1)>.067\n                if permitted.any():\n                    ids=torch.where(permitted)[0]\n                    physical=poses()\n                    for i in ids.tolist():\n                        records[i]=dict(t=t,axis=axis[i].tolist(),state=obs[\'state\'][i].tolist(),poses=physical[i].tolist(),\n                            action=action[i].tolist(),image=hashlib.sha256(rgb[i].cpu().numpy().tobytes()).hexdigest())\n                    for body in (red,blue):\n                        goal=body.pose.p.clone()\n                        goal[ids,:2]+=sign*.03*axis[ids]\n                        body.set_pose(Pose.create_from_pq(p=goal,q=body.pose.q.clone()))\n                    u.scene.px.gpu_apply_rigid_dynamic_data()\n                    fork[ids]=t\n            obs,_,terminated,truncated,info=env.step(action)\n            info=annotate(u,info)\n            table=u._compute_contact_mask(u.gripper_links,u.table_scene.table)\n            grip=u.agent.is_grasping(green)&~table\n            supported=info[\'phase_current\']&(u.scene.get_pairwise_contact_forces(red,blue).norm(dim=1)>.05)\n            high=grip&(bottom_clearance(green.pose,.015)>.04)&supported&(obs[\'state\'][:,22]>.5)\n            streak=torch.where(active&high,streak+1,0)\n            fingers=(u._compute_contact_mask(u.gripper_links,red)|u._compute_contact_mask(u.gripper_links,blue))\n            upper_load=u.scene.get_pairwise_contact_forces(green,red).norm(dim=1)>.05\n            session=torch.cat([active[:,None],grip[:,None],supported[:,None],fingers[:,None],upper_load[:,None],\n                red.pose.p,blue.pose.p,green.pose.p,arm.pose.p,action],dim=1)\n            trace.append(session.cpu().numpy().copy())\n            previous_supported=supported\n            active&=~(terminated.bool()|truncated.bool())\n    path=art/(\'target_%d_%+d.npz\'%(seed,sign))\n    np.savez_compressed(path,values=np.stack(trace),start=initial.cpu().numpy())\n    return dict(seed=seed,sign=sign,episodes=32,records=records,initial_rgb=start_rgb,trace=path.name,\n                sha=hashlib.sha256(path.read_bytes()).hexdigest())\n\n\nenv=make_env()\ntry:\n    obs,_=env.reset(seed=1)\n    net=load_model_source().Agent(\'softmax\',.2,env,{k:obs[k] for k in (\'state\',\'rgb_0\')},\'4\',10,5,\n        env.unwrapped.device,0,30,1,1,critic_use_pi=1,roi_keys=(\'gripper\',\'cube_a\',\'cube_b\',\'cube_c\')).to(env.unwrapped.device)\n    weight=Path(spec[\'checkpoint\'])\n    assert hashlib.sha256(weight.read_bytes()).hexdigest()==spec[\'weights_sha256\']\n    cp=torch.load(weight,map_location=\'cpu\',weights_only=False)\n    net.load_state_dict(cp[\'agent\'],strict=True)\n    net.eval()\n    assert net.uses_release_history and tensor_digest(net.state_dict())==spec[\'model_digest\']\n    restore((cp[\'rng_python\'],cp[\'rng_numpy\'],cp[\'rng_torch\'],cp[\'rng_cuda\']))\n    del cp\n    report=dict(model=spec[\'model_digest\'],training_steps=0,optimizer_steps=0,scenes=[])\n    for seed in spec[\'seeds\']:\n        same=rng_state()\n        for sign in (-1,1):\n            restore(same)\n            report[\'scenes\'].append(rollout(env,net,seed,sign))\n            tmp=art/\'REPORT.pending\'\n            tmp.write_text(json.dumps(report,allow_nan=False))\n            tmp.replace(art/\'REPORT.json\')\n    assert tensor_digest(net.state_dict())==spec[\'model_digest\'] and sum(s[\'episodes\'] for s in report[\'scenes\'])==256\nfinally:\n    env.close()\n    torch.cuda.synchronize()\n(art/\'TEARDOWN_READY.json\').write_text(json.dumps(dict(done=True)))\nos._exit(0)\n','site_entry.py':(D/'site_entry.py').read_text()}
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
pins[str(previous/'artifacts/EVALUATION_RECEIPT.json')]=sha(previous/'artifacts/EVALUATION_RECEIPT.json')
pins[str(previous/'recipe.json')]=sha(previous/'recipe.json')
row={k:oldrow[k] for k in ('priority','priority_tier_requested','require_empty_gpu','validated_rebuilds','guard_retry','automatic_retry','evaluation_peak_covered','dependencies')}
row.update(id=JOB,status='queued',workdir=str(W),kind='physical-feasibility-diagnostic',task='Tower',task_version='Tower-released-StackCube-roles-v1',method='From matched HOME runs, move the supported red and blue blocks together by plus or minus 30 mm perpendicular to the natural green carry. Check policy and held-block displacement with a frozen actor.',seed=30001,deterministic=True,training_job=False,allowed_gpus=[1,3,4,5,6,7],preferred_gpu=3,training_steps=0,optimizer_steps=0,evaluation_episodes=256,max_runtime_seconds=3600,measured_peak_mib=oldrow['measured_peak_mib'],transfer_manifest=pins,command=[oldrow['command'][0],'-B','-u',str(W/'site_entry.py')],env=env,log=str(W/'artifacts/native.log'),supervisor_log=str(W/'artifacts/supervisor.log'))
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
