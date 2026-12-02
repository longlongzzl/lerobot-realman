from pathlib import Path
import json,sys,hashlib,fcntl,shutil,os
Q=QUEUE=Path('/data4/py/claude_queue')
JOB='diag_tower_vertical_carry_1640_2222_20261126_r2'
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
recipe.update(seeds=src['evaluation_seeds'],minimum_transit_margin_m=.012,maximum_increment_m=.005,conditions=['native','height_only'])
spec={**{k:src[k] for k in ('queue','dispatcher_sha256','nonce')},'id':JOB,'checkpoint':str(cp),'checkpoint_sha256':sha(cp)}
files={'long_entry.py':'"""Replay a saved PPO learner from HOME, score each lane, and film an actual episode."""\nfrom pathlib import Path\nimport hashlib\nimport importlib.util\nimport json\nimport os\nimport random\n\nimport gymnasium as gym\nimport imageio.v2 as imageio\nimport numpy as np\nimport sapien\nimport torch\nfrom mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper, Flatten_Multi_RGBDObservationWrapper\nfrom full_task_contract import ENV_ID\nfrom full_task_factory import install\nfrom full_private_bridge import annotate\nfrom lift_geometry import bottom_clearance\nfrom lift_quality import Quality\nfrom model_runtime import load_model_source, tensor_digest\nfrom physx_readonly_runtime import install as bind_physx\n\nwork = Path(__file__).resolve().parent\nart = work / \'artifacts\'\nspec = json.loads((work/\'recipe.json\').read_bytes())\ntask = Path(spec[\'task\'])\ndiscount_probe = None\nif \'discount_observer\' in spec:\n    path=Path(spec[\'discount_observer\'])\n    assert hashlib.sha256(path.read_bytes()).hexdigest()==spec[\'discount_observer_sha256\']\n    module_spec=importlib.util.spec_from_file_location(\'eval_stage_discount_observer\',path)\n    module=importlib.util.module_from_spec(module_spec)\n    module_spec.loader.exec_module(module)\n    discount_probe=module.LowerSupportDiscount()\nos.environ[\'TOWER4_RESET_AUDIT\'] = str(art/\'resets.jsonl\')\ntorch.set_num_threads(2)\ntorch.backends.cudnn.benchmark = False\ntorch.backends.cuda.matmul.allow_tf32 = False\ntorch.backends.cudnn.allow_tf32 = False\nrandom.seed(1)\nnp.random.seed(1)\ntorch.manual_seed(1)\nbind_physx(sapien.physx, spec[\'physx\'])\nsapien.render.set_imgui_ini_filename(str(work/\'cache/imgui.ini\'))\ninstall(task/\'inputs\')\n\ndef make_env():\n    cfg=json.loads((task/\'TRAIN_ENV.json\').read_bytes())\n    raw=gym.make(ENV_ID,num_envs=32,reconfiguration_freq=1,obs_mode=\'rgb+segmentation\',\n                 render_mode=\'rgb_array\',sim_backend=\'physx_cuda\',control_mode=\'pd_joint_target_delta_pos\',**cfg)\n    env=Flatten_Multi_RGBDObservationWrapper(raw,rgb=True,depth=False,state=True)\n    if isinstance(env.action_space,gym.spaces.Dict):\n        env=FlattenActionSpaceWrapper(env)\n    return env\n\ndef rng_state():\n    return random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all()\n\n\ndef restore(state):\n    random.setstate(state[0])\n    np.random.set_state(state[1])\n    torch.set_rng_state(state[2])\n    torch.cuda.set_rng_state_all(state[3])\n\n\nimport pytorch_kinematics as pk\n\n\nclass VerticalCorrection:\n    def __init__(self,u):\n        self.u=u\n        self.chain=pk.build_serial_chain_from_urdf(Path(u.agent.urdf_path).read_bytes(),\'gripper_tcp\').to(device=u.device)\n        assert self.chain.get_joint_parameter_names()==list(u.agent.arm_joint_names)\n        self.base=u.agent.robot.pose.to_transformation_matrix()\n        test=self.base@self.chain.forward_kinematics(u.agent.robot.get_qpos()[:,:7]).get_matrix()\n        assert torch.allclose(test,u.agent.tcp.pose.to_transformation_matrix(),atol=1e-4,rtol=0)\n        self.limits=u.agent.robot.get_qlimits()[0,:7]\n        self.eye=torch.eye(6,device=u.device)\n\n    def calculate(self,action,target,gate,gap):\n        result=action.clone()\n        metrics=torch.zeros((len(gate),3),device=action.device)\n        if not gate.any():return result,metrics\n        ids=torch.where(gate)[0]\n        origin=target[ids]\n        old=action[ids,:7].clamp(-1,1)\n        planned=origin+.05*old\n        within=((planned>=self.limits[:,0])&(planned<=self.limits[:,1])).all(dim=1)\n        base=self.base[ids]\n        pose=base@self.chain.forward_kinematics(planned).get_matrix()\n        desired=self.u.agent.tcp.pose.p[ids,2]+.012-gap[ids]\n        dz=(desired-pose[:,2,3]).clamp(0,.005)\n        twist=torch.zeros((len(ids),6),device=action.device)\n        twist[:,:3]=base[:,2,:3]*dz[:,None]\n        jac=self.chain.jacobian(planned)\n        dq=(jac.transpose(1,2)@torch.linalg.solve(jac@jac.transpose(1,2)+.003**2*self.eye,twist[:,:,None]))[:,:,0]\n        lo=torch.maximum(self.limits[:,0],origin-.05)\n        hi=torch.minimum(self.limits[:,1],origin+.05)\n        room=torch.where(dq>0,hi-planned,planned-lo).clamp_min(0)\n        factor=torch.where(dq.abs()>1e-8,room/dq.abs().clamp_min(1e-8),1.).amin(dim=1).clamp(0,1)\n        next_q=planned+factor[:,None]*dq\n        next_pose=base@self.chain.forward_kinematics(next_q).get_matrix()\n        diff=next_pose[:,:3,3]-pose[:,:3,3]\n        xy=diff[:,:2].norm(dim=1)\n        rot=(pose[:,:3,:3]-next_pose[:,:3,:3]).square().sum((1,2)).sqrt()\n        good=within&(diff[:,2]>.0001)&(diff[:,2]<.0055)&(xy<=.0005)&(rot<=.01)\n        keep=ids[good]\n        result[keep,:7]=((next_q[good]-origin[good])/.05).clamp(-1,1)\n        metrics[keep]=torch.stack([diff[good,2],xy[good],rot[good]],1)\n        assert torch.equal(result[:,7],action[:,7])\n        return result,metrics\n\n\ndef rollout(env,net,seed,assist):\n    torch.manual_seed(seed)\n    obs,info=env.reset(seed=seed,options={\'reconfigure\':True})\n    u=env.unwrapped\n    info=annotate(u,info)\n    correct=VerticalCorrection(u)\n    red,blue,green=u.physical_a,u.physical_b,u.cube_c\n    assert (obs[\'state\'][:,:7]-obs[\'state\'][:,8:15]).abs().max()<.01 and not obs[\'state\'][:,22].any()\n    active=torch.ones(32,dtype=torch.bool,device=u.device)\n    counts=torch.zeros((32,5),dtype=torch.long,device=u.device)\n    times=torch.zeros_like(counts)\n    eligible=torch.zeros_like(active)\n    changed=torch.zeros_like(active)\n    thresholds=torch.tensor([10,10,3,10,20],device=u.device)\n    start_rgb=[hashlib.sha256(x.tobytes()).hexdigest() for x in obs[\'rgb_0\'].cpu().numpy()]\n    records={}\n    trace=[]\n    fields=[\'active\',\'red_lift\',\'supported\',\'green_grip\',\'green_bottom\',\'xy\',\'z\',\'top_pose\',\'top_load\',\'good\',\'success\',\'reward\',\n            \'jaw\',\'vertical_target_add\',\'horizontal_target_error\',\'rotation_error\',\'green_x\',\'green_y\',\'green_z\',\'tcp_x\',\'tcp_y\',\'tcp_z\']\n    with torch.no_grad():\n        for t in range(1,301):\n            mu=net.get_action({\'state\':obs[\'state\'],\'rgb_0\':obs[\'rgb_0\']},info[\'full_private_state\'],deterministic=True,alpha=0.)\n            arm_target=u.agent.controller.controllers[\'arm\']._target_qpos\n            assert torch.allclose(arm_target,obs[\'state\'][:,8:15],rtol=0,atol=1e-5)\n            error=green.pose.p-red.pose.p\n            error[:,2]-=.035\n            gate=eligible&active&(times[:,3]>0)&(error[:,:2].norm(dim=1)>.020)\n            alt,c=correct.calculate(mu,arm_target,gate,error[:,2])\n            pick=(c[:,0]>0)&~changed\n            if pick.any():\n                physical=torch.cat([red.pose.raw_pose,blue.pose.raw_pose,green.pose.raw_pose,u.agent.tcp.pose.raw_pose],dim=1)\n                for i in torch.where(pick)[0].tolist():\n                    records[i]=dict(t=t,original_action=mu[i].tolist(),state=obs[\'state\'][i].tolist(),poses=physical[i].tolist(),\n                        rgb=hashlib.sha256(obs[\'rgb_0\'][i].cpu().numpy().tobytes()).hexdigest())\n                changed|=pick\n            action=alt if assist else mu\n            obs,paid,term,trunc,info=env.step(action)\n            info=annotate(u,info)\n            table=u._compute_contact_mask(u.gripper_links,u.table_scene.table)\n            supported=info[\'phase_current\']&(u.scene.get_pairwise_contact_forces(red,blue).norm(dim=1)>.05)\n            red_lift=u.agent.is_grasping(red)&~table&(bottom_clearance(red.pose,.020)>.04)\n            grip=u.agent.is_grasping(green)&~table\n            bottom=bottom_clearance(green.pose,.015)\n            load=u.scene.get_pairwise_contact_forces(green,red).norm(dim=1)>.05\n            after_lower=supported&(times[:,1]>0)\n            flags=torch.stack([red_lift,supported&(times[:,0]>0),after_lower&grip,after_lower&grip&(bottom>.04),\n                               after_lower&info[\'good_current\']&load&(times[:,3]>0)],dim=1)\n            counts=torch.where(active[:,None]&flags,counts+1,0)\n            times=torch.where((times==0)&(counts>=thresholds),t,times)\n            eligible=after_lower&grip\n            error=green.pose.p-u._stack_pairs.ca._compute_stack_target_pos()\n            sample=torch.cat([torch.stack([active,red_lift,supported,grip,bottom,error[:,:2].norm(dim=1),error[:,2],info[\'ca_current\'],\n                load,info[\'good_current\'],info[\'success\'],paid,action[:,7]],1),c,green.pose.p,u.agent.tcp.pose.p],dim=1)\n            trace.append(sample.cpu().numpy().copy())\n            active&=~(term.bool()|trunc.bool())\n    path=art/(\'height_%d_%d.npz\'%(seed,assist))\n    np.savez_compressed(path,values=np.stack(trace),fields=fields)\n    return dict(seed=seed,assist=assist,episodes=32,records=records,initial_rgb=start_rgb,first=times.tolist(),trace=path.name,\n                sha=hashlib.sha256(path.read_bytes()).hexdigest())\n\nenv=make_env()\ntry:\n    obs,_=env.reset(seed=1)\n    net=load_model_source().Agent(\'softmax\',.2,env,{k:obs[k] for k in (\'state\',\'rgb_0\')},\'4\',10,5,\n        env.unwrapped.device,0,30,1,1,critic_use_pi=1,roi_keys=(\'gripper\',\'cube_a\',\'cube_b\',\'cube_c\')).to(env.unwrapped.device)\n    weight=Path(spec[\'checkpoint\'])\n    assert hashlib.sha256(weight.read_bytes()).hexdigest()==spec[\'weights_sha256\']\n    cp=torch.load(weight,map_location=\'cpu\',weights_only=False)\n    net.load_state_dict(cp[\'agent\'],strict=True)\n    net.eval()\n    assert net.uses_release_history and tensor_digest(net.state_dict())==spec[\'model_digest\']\n    restore((cp[\'rng_python\'],cp[\'rng_numpy\'],cp[\'rng_torch\'],cp[\'rng_cuda\']))\n    del cp\n    report=dict(model=spec[\'model_digest\'],training_steps=0,optimizer_steps=0,scenes=[])\n    for seed in spec[\'seeds\']:\n        same=rng_state()\n        for assist in (False,True):\n            restore(same)\n            report[\'scenes\'].append(rollout(env,net,seed,assist))\n            tmp=art/\'REPORT.pending\'\n            tmp.write_text(json.dumps(report,allow_nan=False))\n            tmp.replace(art/\'REPORT.json\')\n    assert tensor_digest(net.state_dict())==spec[\'model_digest\'] and sum(s[\'episodes\'] for s in report[\'scenes\'])==512\nfinally:\n    env.close()\n    torch.cuda.synchronize()\n(art/\'TEARDOWN_READY.json\').write_text(json.dumps(dict(done=True)))\nos._exit(0)\n','site_entry.py':(D/'site_entry.py').read_text()}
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
row.update(id=JOB,status='queued',workdir=str(W),kind='physical-feasibility-diagnostic',task='Tower',task_version='Tower-released-StackCube-roles-v1',method='Paired original and vertical-assistance diagnostics from HOME using frozen PPO. After an ordered green lift, request up to 5 mm of extra vertical target motion per control, preserving the sampled jaw and bounding horizontal command change to 0.5 mm',seed=30001,deterministic=True,training_job=False,allowed_gpus=[1,3,4,5,6,7],preferred_gpu=3,training_steps=0,optimizer_steps=0,evaluation_episodes=512,max_runtime_seconds=3600,measured_peak_mib=oldrow['measured_peak_mib'],transfer_manifest=pins,command=[oldrow['command'][0],'-B','-u',str(W/'site_entry.py')],env=env,log=str(W/'artifacts/native.log'),supervisor_log=str(W/'artifacts/supervisor.log'))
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
