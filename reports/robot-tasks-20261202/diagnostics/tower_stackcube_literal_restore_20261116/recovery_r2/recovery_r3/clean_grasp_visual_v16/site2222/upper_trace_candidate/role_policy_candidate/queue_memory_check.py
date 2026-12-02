from pathlib import Path
import json,sys,hashlib,fcntl,shutil,os
Q=QUEUE=Path('/data4/py/claude_queue')
JOB='diag_tower_release_role_memory_1640_2222_20261126'
W=WORK=Path('/data4/py')/JOB
D=Path('/data4/py/codex_tower_supported_upper_trace_s1_2222_20261125_r1')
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
              seeds=[839117,593471,713923,427661],modes=['new_upper','release_roles'])
assert not set(recipe['seeds'])&set(src['evaluation_seeds'])
assert not set(recipe['seeds'])&{30003,47281,554063,408791,729134,612047,315914,845162,943281,253709}
spec={**{k:src[k] for k in ('queue','dispatcher_sha256','nonce')},'id':JOB,'checkpoint':str(cp),'checkpoint_sha256':sha(cp)}
files={'long_entry.py':'"""Replay a saved PPO learner from HOME, score each lane, and film an actual episode."""\nfrom pathlib import Path\nimport hashlib\nimport importlib.util\nimport json\nimport os\nimport random\n\nimport gymnasium as gym\nimport imageio.v2 as imageio\nimport numpy as np\nimport sapien\nimport torch\nfrom mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper, Flatten_Multi_RGBDObservationWrapper\nfrom full_task_contract import ENV_ID\nfrom full_task_factory import install\nfrom full_private_bridge import annotate\nfrom lift_geometry import bottom_clearance\nfrom lift_quality import Quality\nfrom model_runtime import load_model_source, tensor_digest\nfrom actor_release_roles import with_release_roles, robot_observation\nfrom physx_readonly_runtime import install as bind_physx\n\nwork = Path(__file__).resolve().parent\nart = work / \'artifacts\'\nspec = json.loads((work/\'recipe.json\').read_bytes())\ntask = Path(spec[\'task\'])\ndiscount_probe = None\nif \'discount_observer\' in spec:\n    path=Path(spec[\'discount_observer\'])\n    assert hashlib.sha256(path.read_bytes()).hexdigest()==spec[\'discount_observer_sha256\']\n    module_spec=importlib.util.spec_from_file_location(\'eval_stage_discount_observer\',path)\n    module=importlib.util.module_from_spec(module_spec)\n    module_spec.loader.exec_module(module)\n    discount_probe=module.LowerSupportDiscount()\nos.environ[\'TOWER4_RESET_AUDIT\'] = str(art/\'resets.jsonl\')\ntorch.set_num_threads(2)\ntorch.backends.cudnn.benchmark = False\ntorch.backends.cuda.matmul.allow_tf32 = False\ntorch.backends.cudnn.allow_tf32 = False\nrandom.seed(1)\nnp.random.seed(1)\ntorch.manual_seed(1)\nbind_physx(sapien.physx, spec[\'physx\'])\nsapien.render.set_imgui_ini_filename(str(work/\'cache/imgui.ini\'))\ninstall(task/\'inputs\')\n\ndef make_env(count):\n    cfg=json.loads((task/\'TRAIN_ENV.json\').read_bytes())\n    raw=gym.make(ENV_ID,num_envs=count,reconfiguration_freq=1,obs_mode=\'rgb+segmentation\',\n                 render_mode=\'rgb_array\',sim_backend=\'physx_cuda\',control_mode=\'pd_joint_target_delta_pos\',**cfg)\n    env=Flatten_Multi_RGBDObservationWrapper(raw,rgb=True,depth=False,state=True)\n    if isinstance(env.action_space,gym.spaces.Dict):\n        env=FlattenActionSpaceWrapper(env)\n    return env\n\n"""Compare two learned upper-stage policies after the same learned R3 lower placement."""\n\nfrom time import monotonic\nimport math\ndef memory():\n    torch.cuda.synchronize()\n    free,total=torch.cuda.mem_get_info()\n    return dict(device_used_mib=math.ceil((total-free)/2**20),device_total_mib=int(total//2**20),\n                torch_peak_allocated_mib=math.ceil(torch.cuda.max_memory_allocated()/2**20),\n                torch_peak_reserved_mib=math.ceil(torch.cuda.max_memory_reserved()/2**20))\nstart=monotonic()\ntrain_env=make_env(128)\neval_env=make_env(32)\ntry:\n    obs,info=train_env.reset(seed=378293,options={\'reconfigure\':True})\n    eval_obs,_=eval_env.reset(seed=378294,options={\'reconfigure\':True})\n    assert obs[\'state\'].shape==(128,23) and eval_obs[\'state\'].shape==(32,23)\n    assert not obs[\'state\'][:,22].any() and not eval_obs[\'state\'][:,22].any()\n    device=train_env.unwrapped.device\n    priv=annotate(train_env.unwrapped,info)[\'full_private_state\']\n    inputs={k:obs[k] for k in (\'state\',\'rgb_0\')}\n    cls=with_release_roles(load_model_source().Agent)\n    agent=cls(\'softmax\',.2,train_env,inputs,\'4\',10,5,device,0,30,1,1,critic_use_pi=1,\n        roi_keys=(\'gripper\',\'cube_a\',\'cube_b\',\'cube_c\')).to(device)\n    cp=torch.load(spec[\'checkpoint\'],map_location=\'cpu\',weights_only=False)\n    agent.load_state_dict(cp[\'agent\'],strict=True)\n    assert tensor_digest(agent.state_dict())==spec[\'model_digest\']\n    saved=cp[\'optimizer\'][\'state\']\n    moments=[v[name].to(device) for v in saved.values() for name in (\'exp_avg\',\'exp_avg_sq\')]\n    assert len(moments)==2*len(saved) and len(saved)>=60\n    scratch_bytes=sum(t.numel()*t.element_size() for t in moments)//2\n    scratch=torch.empty(scratch_bytes,dtype=torch.uint8,device=device)\n    del cp\n    minibatch={k:v.repeat((3,)+(1,)*(v.ndim-1)) for k,v in inputs.items()}\n    private=priv.repeat(3,1)\n    taken=torch.zeros(384,8,device=device)\n    advantages=torch.linspace(-1.,1.,384,device=device)\n    assert minibatch[\'state\'].shape==(384,23) and private.shape==(384,30)\n    readings={}\n    for name,high in [(\'all_lower\',0),(\'all_upper\',1)]:\n        minibatch[\'state\'][:,22]=high\n        agent.zero_grad(set_to_none=True)\n        torch.cuda.synchronize()\n        torch.cuda.reset_peak_memory_stats()\n        _,lp,entropy,v,tcl,_=agent.get_action_and_value(minibatch,action=taken,private_obs=private,adv=advantages)\n        head=agent.feature_net.extractors[\'rgb_0\'].roi_predictor\n        aux=head.last_vis.mean()+head.last_pred_bboxes_float.float().square().mean()*1e-4\n        loss=-(lp*advantages).mean()+.5*v.square().mean()+tcl.mean()+aux-.001*entropy.mean()\n        assert bool(torch.isfinite(loss))\n        loss.backward()\n        norm=torch.nn.utils.clip_grad_norm_(agent.parameters(),1.)\n        assert bool(torch.isfinite(norm)) and float(norm)>0\n        readings[name]=memory()\n        del lp,entropy,v,tcl,aux,loss,norm\n    assert tensor_digest(agent.state_dict())==spec[\'model_digest\']\n    result=dict(passed=True,resident_physics=[128,32],sampled_controls=0,optimizer_updates=0,\n        input=\'128 rendered HOME states repeated to size 384 with the recorded handoff field set low or high\',\n        native_Adam_moment_tensors=len(moments),additional_scratch_mib=math.ceil(scratch.numel()/2**20),\n        readings=readings,elapsed=monotonic()-start,model=spec[\'model_digest\'])\n    (art/\'MEMORY_RESULT.json\').write_text(json.dumps(result,allow_nan=False))\nfinally:\n    eval_env.close()\n    train_env.close()\n    torch.cuda.synchronize()\n(art/\'TEARDOWN_READY.json\').write_text(json.dumps(dict(done=True)))\nos._exit(0)\n','site_entry.py':(D/'site_entry.py').read_text()}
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
row.update(id=JOB,status='queued',workdir=str(W),kind='physical-feasibility-diagnostic',task='Tower',task_version='Tower-qualified-upper-trace',method='Isolated GPU memory measurement with 128 training and 32 evaluation environments, recorded optimizer moment tensors, and lower and upper backward passes on a 384-row minibatch; no optimizer step.',seed=378293,deterministic=True,training_job=False,allowed_gpus=[1,3,4,5,6,7],preferred_gpu=3,training_steps=0,optimizer_steps=0,evaluation_episodes=0,max_runtime_seconds=3600,measured_peak_mib=7501,transfer_manifest=pins,command=[oldrow['command'][0],'-B','-u',str(W/'site_entry.py')],env=env,log=str(W/'artifacts/native.log'),supervisor_log=str(W/'artifacts/supervisor.log'))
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
