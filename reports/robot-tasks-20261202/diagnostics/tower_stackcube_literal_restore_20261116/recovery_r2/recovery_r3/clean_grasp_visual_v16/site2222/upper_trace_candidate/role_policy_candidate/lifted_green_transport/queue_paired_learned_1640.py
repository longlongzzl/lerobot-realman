from pathlib import Path
import json,sys,hashlib,fcntl,shutil,os
Q=QUEUE=Path('/data4/py/claude_queue')
JOB='diag_tower_paired_learned_carry_1640_2222_20261126'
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

IT=1640
candidate=Path('/data4/py/codex_tower_green_postlift_stack_s1_2222_20261126_r1')
matched={}
extra={}
for k,w,version in [('old',D,'tower_phase_handoff_v1'),('new',candidate,'tower_green_postlift_stack_v1')]:
    formal=w/'artifacts/native'/('evaluation_%04d.json'%IT)
    ff=json.loads(formal.read_bytes())
    assert ff['iteration']==IT and ff['training_model_step']==IT*12288 and ff['reward_version']==version
    weight=w/'artifacts/native'/('milestone_%04d.pt'%IT)
    if not weight.is_file():
        name='released_roles_ref095' if k=='old' else 'green_postlift'
        folder=Path('/data4/py')/('diag_tower_%s_checkpoints_2222_20261126'%name)
        notes=[j for path in folder.glob('*.json') if (j:=json.loads(path.read_bytes()))['iteration']==IT and j['model']==ff['model_digest']]
        assert notes,'No immutable matching checkpoint'
        weight=Path(notes[0]['checkpoint'])
        assert sha(weight)==notes[0]['sha']
    matched[k]=dict(path=str(weight),sha256=sha(weight),model=ff['model_digest'],step=ff['training_model_step'])
    extra[str(weight)]=sha(weight);extra[str(formal)]=sha(formal)
for fn in ('TRAIN_CONFIG.json','TRAIN_ENV.json','model_runtime.py','actor_phase_routes.py','actor_target_roles.py','actor_release_roles.py','release_history.py','full_task_factory.py','full_private_bridge.py'):
    assert (candidate/fn).read_bytes()==(D/fn).read_bytes(),fn
    extra[str(candidate/fn)]=sha(candidate/fn)
matched['donor']=dict(path=str(cp),sha256=sha(cp),model=ev['model_digest'],step=1640*12288)
recipe.update(seeds=src['evaluation_seeds'],learners=matched,conditions=['old','new'],common_prefix='frozen neural HOME policy through supported green lift')

spec={**{k:src[k] for k in ('queue','dispatcher_sha256','nonce')},'id':JOB,'checkpoint':str(cp),'checkpoint_sha256':sha(cp)}
files={'long_entry.py':'"""Replay a saved PPO learner from HOME, score each lane, and film an actual episode."""\nfrom pathlib import Path\nimport hashlib\nimport importlib.util\nimport json\nimport os\nimport random\n\nimport gymnasium as gym\nimport imageio.v2 as imageio\nimport numpy as np\nimport sapien\nimport torch\nfrom mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper, Flatten_Multi_RGBDObservationWrapper\nfrom full_task_contract import ENV_ID\nfrom full_task_factory import install\nfrom full_private_bridge import annotate\nfrom lift_geometry import bottom_clearance\nfrom lift_quality import Quality\nfrom model_runtime import load_model_source, tensor_digest\nfrom physx_readonly_runtime import install as bind_physx\n\nwork = Path(__file__).resolve().parent\nart = work / \'artifacts\'\nspec = json.loads((work/\'recipe.json\').read_bytes())\ntask = Path(spec[\'task\'])\ndiscount_probe = None\nif \'discount_observer\' in spec:\n    path=Path(spec[\'discount_observer\'])\n    assert hashlib.sha256(path.read_bytes()).hexdigest()==spec[\'discount_observer_sha256\']\n    module_spec=importlib.util.spec_from_file_location(\'eval_stage_discount_observer\',path)\n    module=importlib.util.module_from_spec(module_spec)\n    module_spec.loader.exec_module(module)\n    discount_probe=module.LowerSupportDiscount()\nos.environ[\'TOWER4_RESET_AUDIT\'] = str(art/\'resets.jsonl\')\ntorch.set_num_threads(2)\ntorch.backends.cudnn.benchmark = False\ntorch.backends.cuda.matmul.allow_tf32 = False\ntorch.backends.cudnn.allow_tf32 = False\nrandom.seed(1)\nnp.random.seed(1)\ntorch.manual_seed(1)\nbind_physx(sapien.physx, spec[\'physx\'])\nsapien.render.set_imgui_ini_filename(str(work/\'cache/imgui.ini\'))\ninstall(task/\'inputs\')\n\ndef make_env():\n    cfg=json.loads((task/\'TRAIN_ENV.json\').read_bytes())\n    raw=gym.make(ENV_ID,num_envs=32,reconfiguration_freq=1,obs_mode=\'rgb+segmentation\',\n                 render_mode=\'rgb_array\',sim_backend=\'physx_cuda\',control_mode=\'pd_joint_target_delta_pos\',**cfg)\n    env=Flatten_Multi_RGBDObservationWrapper(raw,rgb=True,depth=False,state=True)\n    if isinstance(env.action_space,gym.spaces.Dict):\n        env=FlattenActionSpaceWrapper(env)\n    return env\n\ndef rng_state():\n    return random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all()\n\n\ndef restore(state):\n    random.setstate(state[0])\n    np.random.set_state(state[1])\n    torch.set_rng_state(state[2])\n    torch.cuda.set_rng_state_all(state[3])\n\n\n"""Two learned suffixes see the same genuinely held green block after a shared learned prefix."""\ndef frozen_policy(env, observation, cp_spec):\n    inputs={k:observation[k] for k in (\'state\',\'rgb_0\')}\n    policy=load_model_source().Agent(\'softmax\',.2,env,inputs,\'4\',10,5,env.unwrapped.device,0,30,1,1,\n        critic_use_pi=1,roi_keys=(\'gripper\',\'cube_a\',\'cube_b\',\'cube_c\')).to(env.unwrapped.device)\n    path=Path(cp_spec[\'path\'])\n    assert hashlib.sha256(path.read_bytes()).hexdigest()==cp_spec[\'sha256\']\n    checkpoint=torch.load(path,map_location=\'cpu\',weights_only=False)\n    policy.load_state_dict(checkpoint[\'agent\'],strict=True)\n    assert policy.uses_release_history and checkpoint[\'model_step\']==cp_spec[\'step\']\n    assert tensor_digest(policy.state_dict())==cp_spec[\'model\']\n    policy.eval()\n    return policy\n\ndef rollout(env,donor,suffix,seed,label):\n    torch.manual_seed(seed)\n    obs,info=env.reset(seed=seed,options={\'reconfigure\':True})\n    u=env.unwrapped\n    info=annotate(u,info)\n    assert (obs[\'state\'][:,:7]-obs[\'state\'][:,8:15]).abs().max()<.01 and not obs[\'state\'][:,22].any()\n    init=[hashlib.sha256(im.tobytes()).hexdigest() for im in obs[\'rgb_0\'].cpu().numpy()]\n    red,blue,green=u.physical_a,u.physical_b,u.cube_c\n    active=torch.ones(32,device=u.device,dtype=torch.bool)\n    run=torch.zeros((32,6),device=u.device,dtype=torch.long)\n    first=torch.zeros_like(run)\n    thresholds=torch.tensor([3,10,10,3,10,20],device=u.device)\n    fields=[\'active\',\'lower\',\'held\',\'bottom\',\'xy\',\'z\',\'top_pose\',\'top_load\',\'good\',\'success\',\'jaw\',\'jaw_clear\']\n    events={}\n    traces=[]\n    actions=[]\n    with torch.no_grad():\n        for t in range(1,301):\n            inputs={k:obs[k] for k in (\'state\',\'rgb_0\')}\n            priv=info[\'full_private_state\']\n            native=donor.get_action(inputs,priv,deterministic=True,alpha=0.)\n            switched=(first[:,4]>0)&active\n            entering=switched&(first[:,4]==t-1)\n            for i in torch.where(entering)[0].tolist():\n                events[i]=dict(t=t,rgb=hashlib.sha256(obs[\'rgb_0\'][i].cpu().numpy().tobytes()).hexdigest(),\n                    state=obs[\'state\'][i].tolist(),poses=priv[i,:28].tolist(),donor_action=native[i].tolist())\n            action=native\n            if switched.any():\n                learned=suffix.get_action(inputs,priv,deterministic=True,alpha=0.)\n                action=torch.where(switched[:,None],learned,native)\n            actions.append(action.cpu().numpy().copy())\n            obs,_,term,trunc,info=env.step(action)\n            info=annotate(u,info)\n            table=u._compute_contact_mask(u.gripper_links,u.table_scene.table)\n            rg=u.agent.is_grasping(red)&~table\n            gg=u.agent.is_grasping(green)&~table\n            red_high=bottom_clearance(red.pose,.020)>.04\n            bottom=bottom_clearance(green.pose,.015)\n            lower=info[\'phase_current\']&(u.scene.get_pairwise_contact_forces(red,blue).norm(dim=1)>.05)\n            top_load=u.scene.get_pairwise_contact_forces(green,red).norm(dim=1)>.05\n            jaw_clear=~u._compute_contact_mask(u.gripper_links,green)\n            lower_finished=lower&(first[:,2]>0)\n            good=lower_finished&top_load&info[\'good_current\']\n            flags=torch.stack([rg,rg&red_high,(first[:,1]>0)&lower,lower_finished&gg,\n                lower_finished&gg&(bottom>.04),(first[:,4]>0)&good],dim=1)\n            run=torch.where(active[:,None]&flags,run+1,0)\n            first=torch.where((first==0)&(run>=thresholds),t,first)\n            offset=green.pose.p-u._stack_pairs.ca._compute_stack_target_pos()\n            traces.append(torch.stack([active,lower,gg,bottom,offset[:,:2].norm(dim=1),offset[:,2],info[\'ca_current\'],\n                top_load,info[\'good_current\'],info[\'success\'],action[:,7],jaw_clear],dim=1).cpu().numpy().copy())\n            active&=~(term.bool()|trunc.bool())\n    path=art/(\'held_%s_%d.npz\'%(label,seed))\n    np.savez_compressed(path,fields=fields,values=np.stack(traces),issued=np.stack(actions))\n    return dict(seed=seed,label=label,episodes=32,initial_rgb=init,first=first.tolist(),events=events,trace=path.name,\n                sha=hashlib.sha256(path.read_bytes()).hexdigest())\n\nenv=make_env()\ntry:\n    obs,_=env.reset(seed=1)\n    policies={k:frozen_policy(env,obs,v) for k,v in spec[\'learners\'].items()}\n    cp=torch.load(spec[\'learners\'][\'donor\'][\'path\'],map_location=\'cpu\',weights_only=False)\n    restore((cp[\'rng_python\'],cp[\'rng_numpy\'],cp[\'rng_torch\'],cp[\'rng_cuda\']))\n    del cp\n    rep=dict(models=spec[\'learners\'],training_steps=0,optimizer_steps=0,scenes=[])\n    for seed in spec[\'seeds\']:\n        same=rng_state()\n        for label in (\'old\',\'new\'):\n            restore(same)\n            rep[\'scenes\'].append(rollout(env,policies[\'donor\'],policies[label],seed,label))\n            staging=art/\'REPORT.pending\'\n            staging.write_text(json.dumps(rep,allow_nan=False))\n            staging.replace(art/\'REPORT.json\')\n    assert sum(s[\'episodes\'] for s in rep[\'scenes\'])==512\n    assert all(tensor_digest(p.state_dict())==spec[\'learners\'][key][\'model\'] for key,p in policies.items())\nfinally:\n    env.close()\n    torch.cuda.synchronize()\n(art/\'TEARDOWN_READY.json\').write_text(json.dumps(dict(done=True)))\nos._exit(0)\n','site_entry.py':(D/'site_entry.py').read_text()}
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
pins.update(extra)
pins[str(official)]=sha(official)
pins[str(cp)]=sha(cp)
pins[str(previous/'artifacts/EVALUATION_RECEIPT.json')]=sha(previous/'artifacts/EVALUATION_RECEIPT.json')
pins[str(previous/'recipe.json')]=sha(previous/'recipe.json')
row={k:oldrow[k] for k in ('priority','priority_tier_requested','require_empty_gpu','validated_rebuilds','guard_retry','automatic_retry','evaluation_peak_covered','dependencies')}
row.update(id=JOB,status='queued',workdir=str(W),kind='physical-feasibility-diagnostic',task='Tower',task_version='Tower-released-StackCube-roles-v1',method='Pair two equal-step learned policies at the same physical green lift produced by a frozen learned prefix from HOME. Compare their subsequent unaided arm and jaw commands. No optimizer and no scripted motor actions.',seed=30001,deterministic=True,training_job=False,allowed_gpus=[1,3,4,5,6,7],preferred_gpu=3,training_steps=0,optimizer_steps=0,evaluation_episodes=512,max_runtime_seconds=3600,measured_peak_mib=oldrow['measured_peak_mib']+256,transfer_manifest=pins,command=[oldrow['command'][0],'-B','-u',str(W/'site_entry.py')],env=env,log=str(W/'artifacts/native.log'),supervisor_log=str(W/'artifacts/supervisor.log'))
sys.path.insert(0,str(Q))
import ops14c_dispatcher as dispatcher
assert dispatcher.verified(row)
status = 'occupied'
picked = None
visible = []
empty_card_decisions = {}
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
            decision = dispatcher.admission(dict(row), gpu, uuid, total, free, [])
            empty_card_decisions[gpu]=[str(x)[:200] for x in decision]
            if not decision[0]:
                continue
            visible.append(gpu)
        if visible:
            picked = next((gpu for gpu in visible if gpu != 1), visible[0])
            row.update(preferred_gpu=picked, allowed_gpus=[picked], status='queued', hold_reason='')
            assert raw.endswith(b'\n')
            temp = QUEUE / (JOB + '.enqueue.tmp')
            temp.write_bytes(raw + json.dumps(row, sort_keys=True).encode() + b'\n')
            os.replace(temp, queue_file)
            status = 'queued'

print(json.dumps({'id': JOB, 'result': status, 'priority': 90, 'site': '2222', 'gpu': picked, 'eligible': visible, 'empty_card_decisions': empty_card_decisions}))
