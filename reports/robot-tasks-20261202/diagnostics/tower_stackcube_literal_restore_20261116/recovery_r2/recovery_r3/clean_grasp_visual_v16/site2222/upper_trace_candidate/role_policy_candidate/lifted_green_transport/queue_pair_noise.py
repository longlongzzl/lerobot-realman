from pathlib import Path
import json,sys,hashlib,fcntl,shutil,os
Q=QUEUE=Path('/data4/py/claude_queue')
JOB='diag_tower_pair_upper_noise_1640_2222_20261126'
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
recipe.update(seeds=list(range(411031,411063)),action_seed_offset=901217,alpha=1.,policy_sampler='native_get_action_and_value')
spec={**{k:src[k] for k in ('queue','dispatcher_sha256','nonce')},'id':JOB,'checkpoint':str(cp),'checkpoint_sha256':sha(cp)}
files={'long_entry.py':'"""Replay a saved PPO learner from HOME, score each lane, and film an actual episode."""\nfrom pathlib import Path\nimport hashlib\nimport importlib.util\nimport json\nimport os\nimport random\n\nimport gymnasium as gym\nimport imageio.v2 as imageio\nimport numpy as np\nimport sapien\nimport torch\nfrom mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper, Flatten_Multi_RGBDObservationWrapper\nfrom full_task_contract import ENV_ID\nfrom full_task_factory import install\nfrom full_private_bridge import annotate\nfrom lift_geometry import bottom_clearance\nfrom lift_quality import Quality\nfrom model_runtime import load_model_source, tensor_digest\nfrom physx_readonly_runtime import install as bind_physx\n\nwork = Path(__file__).resolve().parent\nart = work / \'artifacts\'\nspec = json.loads((work/\'recipe.json\').read_bytes())\ntask = Path(spec[\'task\'])\ndiscount_probe = None\nif \'discount_observer\' in spec:\n    path=Path(spec[\'discount_observer\'])\n    assert hashlib.sha256(path.read_bytes()).hexdigest()==spec[\'discount_observer_sha256\']\n    module_spec=importlib.util.spec_from_file_location(\'eval_stage_discount_observer\',path)\n    module=importlib.util.module_from_spec(module_spec)\n    module_spec.loader.exec_module(module)\n    discount_probe=module.LowerSupportDiscount()\nos.environ[\'TOWER4_RESET_AUDIT\'] = str(art/\'resets.jsonl\')\ntorch.set_num_threads(2)\ntorch.backends.cudnn.benchmark = False\ntorch.backends.cuda.matmul.allow_tf32 = False\ntorch.backends.cudnn.allow_tf32 = False\nrandom.seed(1)\nnp.random.seed(1)\ntorch.manual_seed(1)\nbind_physx(sapien.physx, spec[\'physx\'])\nsapien.render.set_imgui_ini_filename(str(work/\'cache/imgui.ini\'))\ninstall(task/\'inputs\')\n\ndef make_env():\n    cfg=json.loads((task/\'TRAIN_ENV.json\').read_bytes())\n    raw=gym.make(ENV_ID,num_envs=32,reconfiguration_freq=1,obs_mode=\'rgb+segmentation\',\n                 render_mode=\'rgb_array\',sim_backend=\'physx_cuda\',control_mode=\'pd_joint_target_delta_pos\',**cfg)\n    env=Flatten_Multi_RGBDObservationWrapper(raw,rgb=True,depth=False,state=True)\n    if isinstance(env.action_space,gym.spaces.Dict):\n        env=FlattenActionSpaceWrapper(env)\n    return env\n\ndef rng_state():\n    return random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all()\n\n\ndef restore(state):\n    random.setstate(state[0])\n    np.random.set_state(state[1])\n    torch.set_rng_state(state[2])\n    torch.cuda.set_rng_state_all(state[3])\n\n\ndef rollout(env,net,seed,control):\n    torch.manual_seed(seed)\n    obs,info=env.reset(seed=seed,options={\'reconfigure\':True})\n    u=env.unwrapped\n    info=annotate(u,info)\n    torch.manual_seed(seed+901217)\n    assert (obs[\'state\'][:,:7]-obs[\'state\'][:,8:15]).abs().max()<.01 and not obs[\'state\'][:,22].any()\n    a,b,c=u.physical_a,u.physical_b,u.cube_c\n    active=torch.ones(32,device=u.device,dtype=torch.bool)\n    run=torch.zeros((32,6),device=u.device,dtype=torch.long)\n    first=torch.zeros_like(run)\n    remaining=torch.full((32,),300,device=u.device,dtype=torch.long)\n    thresholds=torch.tensor([3,10,10,3,10,20],device=u.device)\n    trace=[]\n    actions=[]\n    captures={}\n    initial_rgb=[hashlib.sha256(x.tobytes()).hexdigest() for x in obs[\'rgb_0\'].cpu().numpy()]\n    sigma=net.actor_logstd.detach().exp()\n    max_diff=0.\n    fields=[\'active\',\'red_grip\',\'red_bottom\',\'lower\',\'green_grip\',\'green_bottom\',\'xy\',\'z\',\'top_pose\',\'top_load\',\'good\',\'success\',\n            \'reward\',\'value\',\'sampled_jaw\',\'mean_jaw\',\'latch_before\']\n    with torch.no_grad():\n        for tick in range(1,301):\n            inputs={k:obs[k] for k in (\'state\',\'rgb_0\')}\n            latch=inputs[\'state\'][:,22].clone()\n            action,logprob,_,value,_,_=net.get_action_and_value(inputs,private_obs=info[\'full_private_state\'],alpha=1.)\n            mean=net._action_domain_last_mean\n            checked=torch.distributions.Normal(mean,sigma).log_prob(action).sum(-1)\n            max_diff=max(max_diff,float((logprob-checked).abs().max()))\n            have=active&(first[:,4]>0)\n            starts=have&(first[:,4]==tick-1)\n            for lane in torch.where(starts)[0].tolist():\n                captures[lane]=dict(tick=tick,rgb=hashlib.sha256(obs[\'rgb_0\'][lane].cpu().numpy().tobytes()).hexdigest(),\n                    state=obs[\'state\'][lane].tolist(),poses=info[\'full_private_state\'][lane,:28].tolist(),\n                    mean=mean[lane].tolist(),sampled=action[lane].tolist())\n            issued=action.clone()\n            if control==\'jaw_mean\':issued[have,7]=mean[have,7]\n            if control==\'arm_mean\':issued[have,:7]=mean[have,:7]\n            axes={\'jaw_mean\':slice(0,7),\'arm_mean\':slice(7,8),\'sample\':slice(0,8)}[control]\n            assert torch.equal(action[:,axes],issued[:,axes]) and torch.equal(action[~have],issued[~have])\n            actions.append(issued.cpu().numpy().copy())\n            obs,paid,term,trunc,info=env.step(issued)\n            info=annotate(u,info)\n            table=u._compute_contact_mask(u.gripper_links,u.table_scene.table)\n            rg=u.agent.is_grasping(a)&~table\n            gg=u.agent.is_grasping(c)&~table\n            rh=bottom_clearance(a.pose,.020);gh=bottom_clearance(c.pose,.015)\n            lower=info[\'phase_current\']&(u.scene.get_pairwise_contact_forces(a,b).norm(dim=1)>.05)\n            top_load=u.scene.get_pairwise_contact_forces(c,a).norm(dim=1)>.05\n            err=c.pose.p-u._stack_pairs.ca._compute_stack_target_pos()\n            after=lower&(first[:,2]>0)\n            flags=torch.stack([rg,rg&(rh>.04),(first[:,1]>0)&lower,after&gg,after&gg&(gh>.04),\n                (first[:,4]>0)&after&top_load&info[\'good_current\']],dim=1)\n            run=torch.where(active[:,None]&flags,run+1,0)\n            first=torch.where((first==0)&(run>=thresholds),tick,first)\n            trace.append(torch.stack([active,rg,rh,lower,gg,gh,err[:,:2].norm(dim=1),err[:,2],info[\'ca_current\'],top_load,\n                info[\'good_current\'],info[\'success\'],paid,value.flatten(),action[:,7],mean[:,7],latch],1).cpu().numpy().copy())\n            done=active&(term.bool()|trunc.bool())\n            remaining[done]=tick\n            active&=~done\n    assert max_diff<.0002\n    f=art/(\'sample_%d_%s.npz\'%(seed,control))\n    np.savez_compressed(f,values=np.stack(trace),fields=fields,issued=np.stack(actions))\n    return dict(seed=seed,control=control,initial_rgb=initial_rgb,captures=captures,action_seed=seed+901217,episodes=32,trace=f.name,sha=hashlib.sha256(f.read_bytes()).hexdigest(),\n        first=first.tolist(),end=remaining.tolist(),effective_std=sigma.flatten().tolist(),logprob_error=max_diff)\n\nenv=make_env()\ntry:\n    obs,_=env.reset(seed=1)\n    net=load_model_source().Agent(\'softmax\',.2,env,{k:obs[k] for k in (\'state\',\'rgb_0\')},\'4\',10,5,\n        env.unwrapped.device,0,30,1,1,critic_use_pi=1,roi_keys=(\'gripper\',\'cube_a\',\'cube_b\',\'cube_c\')).to(env.unwrapped.device)\n    weight=Path(spec[\'checkpoint\'])\n    assert hashlib.sha256(weight.read_bytes()).hexdigest()==spec[\'weights_sha256\']\n    cp=torch.load(weight,map_location=\'cpu\',weights_only=False)\n    net.load_state_dict(cp[\'agent\'],strict=True)\n    net.eval()\n    assert net.uses_release_history and tensor_digest(net.state_dict())==spec[\'model_digest\']\n    restore((cp[\'rng_python\'],cp[\'rng_numpy\'],cp[\'rng_torch\'],cp[\'rng_cuda\']))\n    del cp\n    report=dict(model=spec[\'model_digest\'],training_steps=0,optimizer_steps=0,scenes=[])\n    for seed in spec[\'seeds\']:\n        start_rng=rng_state()\n        baseline=rollout(env,net,seed,\'sample\')\n        end_rng=rng_state()\n        report[\'scenes\'].append(baseline)\n        if baseline[\'captures\']:\n            for condition in (\'jaw_mean\',\'arm_mean\'):\n                restore(start_rng)\n                report[\'scenes\'].append(rollout(env,net,seed,condition))\n        restore(end_rng)\n        draft=art/\'REPORT.pending\'\n        draft.write_text(json.dumps(report,allow_nan=False))\n        draft.replace(art/\'REPORT.json\')\n    assert tensor_digest(net.state_dict())==spec[\'model_digest\']\n    assert sum(s[\'control\']==\'sample\' for s in report[\'scenes\'])==32\nfinally:\n    env.close()\n    torch.cuda.synchronize()\n(art/\'TEARDOWN_READY.json\').write_text(json.dumps(dict(done=True)))\nos._exit(0)\n','site_entry.py':(D/'site_entry.py').read_text()}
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
row.update(id=JOB,status='queued',workdir=str(W),kind='physical-feasibility-diagnostic',task='Tower',task_version='Tower-released-StackCube-roles-v1',method='Native sampling from HOME. At a genuine supported green lift, pair independent changes to jaw or arm sampling using the respective native conditional mean. Frozen parameters, no optimizer.',seed=411031,deterministic=False,training_job=False,allowed_gpus=[1,3,4,5,6,7],preferred_gpu=3,training_steps=0,optimizer_steps=0,baseline_episodes=1024,evaluation_episodes_max=3072,max_runtime_seconds=10800,measured_peak_mib=oldrow['measured_peak_mib'],transfer_manifest=pins,command=[oldrow['command'][0],'-B','-u',str(W/'site_entry.py')],env=env,log=str(W/'artifacts/native.log'),supervisor_log=str(W/'artifacts/supervisor.log'))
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
