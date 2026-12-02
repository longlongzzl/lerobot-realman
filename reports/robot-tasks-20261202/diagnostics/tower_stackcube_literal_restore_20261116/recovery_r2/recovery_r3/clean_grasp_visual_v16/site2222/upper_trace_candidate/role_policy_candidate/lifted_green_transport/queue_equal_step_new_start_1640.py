"""Stage a bounded Tower replay using the host's documented short-evaluation contract."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys

Q=Path('/data4/py/claude_queue')
sys.path.insert(0,str(Q))
import ops14c_dispatcher as dispatcher
from short_eval_2222 import PROTOCOL_FIELDS, admission_errors
from short_eval_dispatch import sha
IT=1640
group='fixed'
BASE=Path('/data4/py')
D=BASE/'codex_tower_green_postlift_stack_s1_2222_20261126_r1'
job='eval_tower_equal_step_new_start_1640_2222_20261127'
W=BASE/job
A=W/'artifacts'
for sub in (A,W/'tmp',W/'cache'):
    sub.mkdir(parents=True,exist_ok=True)
def write(name,content):
    path=W/name
    data=content.encode('utf8')
    if path.exists():
        assert path.read_bytes()==data,path
    else:
        path.write_bytes(data)
    return path
def record(name,data):
    return write(name,json.dumps(data,sort_keys=True,indent=2))
source=json.loads((D/'row.json').read_bytes())
py=source['command'][0]
training=json.loads((D/'LONG_SPEC.json').read_bytes())
cp=D/('artifacts/native/milestone_%04d.pt'%IT)
official=D/('artifacts/native/evaluation_%04d.json'%IT)
ev=json.loads(official.read_bytes())
assert ev['iteration']==IT and ev['episodes']==256 and ev['reward_version']=='tower_green_postlift_stack_v1'
if not cp.is_file():
    proofs=BASE/'diag_tower_green_postlift_checkpoints_2222_20261126'
    matches=[note for path in proofs.glob('*.json') if (note:=json.loads(path.read_bytes()))['iteration']==IT and note['model']==ev['model_digest']]
    assert matches,'The exact official learner has not been preserved'
    cp=Path(matches[0]['checkpoint'])
    assert cp.is_file() and sha(cp)==matches[0]['sha']
fixed=training['evaluation_seeds']
unseen=[554063,408791,729134,612047,315914,845162,943281,253709]
assert len(set(unseen))==8 and not set(fixed)&set(unseen)
seeds=fixed if group=='fixed' else unseen
recipe=dict(iteration=IT,group=group,seeds=seeds,checkpoint=str(cp),weights_sha256=sha(cp),task=str(D),physx=training['physx_shared_library'])

old=BASE/'codex_tower_released_stack_roles_ref095_s1_2222_20261126_r1'
reference=BASE/'eval_tower_ref_roles_1640_fixed_2222_20261126'
rr=json.loads((reference/'artifacts/EVALUATION_RECEIPT.json').read_bytes())
rb=json.loads((reference/'recipe.json').read_bytes())
assert rr['passed'] and rr['training_steps']==rr['optimizer_steps']==0 and rr['episodes']==256
old_cp=Path(rb['checkpoint'])
original_eval=old/'artifacts/native/evaluation_1640.json'
oe=json.loads(original_eval.read_bytes())
assert oe['iteration']==IT==1640 and oe['reward_version']=='tower_phase_handoff_v1' and oe['model_digest']==rb['model_digest']
assert oe['training_model_step']==ev['training_model_step']==20152320 and sha(old_cp)==rb['weights_sha256']
old_model=dict(path=str(old_cp),sha256=sha(old_cp),model=oe['model_digest'],step=20152320)
new_model=dict(path=str(cp),sha256=sha(cp),model=ev['model_digest'],step=20152320)
recipe.update(learners=dict(donor=new_model,old=old_model,new=new_model),conditions=['old','new'])
new_ref=BASE/'eval_tower_green_postlift_1640_fixed_2222_20261126'
new_receipt=json.loads((new_ref/'artifacts/EVALUATION_RECEIPT.json').read_bytes())
assert new_receipt['passed'] and new_receipt['episodes']==256 and new_receipt['optimizer_steps']==0
additional=[old_cp,original_eval,reference/'recipe.json',reference/'artifacts/EVALUATION_RECEIPT.json',new_ref/'recipe.json',new_ref/'artifacts/EVALUATION_RECEIPT.json']
for name in ('TRAIN_CONFIG.json','TRAIN_ENV.json','model_runtime.py','actor_release_roles.py','actor_target_roles.py','full_task_factory.py','inputs/tower4_env.py'):
    assert (old/name).read_bytes()==(D/name).read_bytes(),name
    additional.extend([old/name,D/name])

observer=None
native_code='"""Replay a saved PPO learner from HOME, score each lane, and film an actual episode."""\nfrom pathlib import Path\nimport hashlib\nimport importlib.util\nimport json\nimport os\nimport random\n\nimport gymnasium as gym\nimport imageio.v2 as imageio\nimport numpy as np\nimport sapien\nimport torch\nfrom mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper, Flatten_Multi_RGBDObservationWrapper\nfrom full_task_contract import ENV_ID\nfrom full_task_factory import install\nfrom full_private_bridge import annotate\nfrom lift_geometry import bottom_clearance\nfrom lift_quality import Quality\nfrom model_runtime import load_model_source, tensor_digest\nfrom physx_readonly_runtime import install as bind_physx\n\nwork = Path(__file__).resolve().parent\nart = work / \'artifacts\'\nspec = json.loads((work/\'recipe.json\').read_bytes())\ntask = Path(spec[\'task\'])\ndiscount_probe = None\nif \'discount_observer\' in spec:\n    path=Path(spec[\'discount_observer\'])\n    assert hashlib.sha256(path.read_bytes()).hexdigest()==spec[\'discount_observer_sha256\']\n    module_spec=importlib.util.spec_from_file_location(\'eval_stage_discount_observer\',path)\n    module=importlib.util.module_from_spec(module_spec)\n    module_spec.loader.exec_module(module)\n    discount_probe=module.LowerSupportDiscount()\nos.environ[\'TOWER4_RESET_AUDIT\'] = str(art/\'resets.jsonl\')\ntorch.set_num_threads(2)\ntorch.backends.cudnn.benchmark = False\ntorch.backends.cuda.matmul.allow_tf32 = False\ntorch.backends.cudnn.allow_tf32 = False\nrandom.seed(1)\nnp.random.seed(1)\ntorch.manual_seed(1)\nbind_physx(sapien.physx, spec[\'physx\'])\nsapien.render.set_imgui_ini_filename(str(work/\'cache/imgui.ini\'))\ninstall(task/\'inputs\')\n\ndef make_env():\n    cfg=json.loads((task/\'TRAIN_ENV.json\').read_bytes())\n    raw=gym.make(ENV_ID,num_envs=32,reconfiguration_freq=1,obs_mode=\'rgb+segmentation\',\n                 render_mode=\'rgb_array\',sim_backend=\'physx_cuda\',control_mode=\'pd_joint_target_delta_pos\',**cfg)\n    env=Flatten_Multi_RGBDObservationWrapper(raw,rgb=True,depth=False,state=True)\n    if isinstance(env.action_space,gym.spaces.Dict):\n        env=FlattenActionSpaceWrapper(env)\n    return env\n\ndef rng_state():\n    return random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all()\n\n\ndef restore(state):\n    random.setstate(state[0])\n    np.random.set_state(state[1])\n    torch.set_rng_state(state[2])\n    torch.cuda.set_rng_state_all(state[3])\n\n\n"""Two learned suffixes see the same genuinely held green block after a shared learned prefix."""\ndef frozen_policy(env, observation, cp_spec):\n    inputs={k:observation[k] for k in (\'state\',\'rgb_0\')}\n    policy=load_model_source().Agent(\'softmax\',.2,env,inputs,\'4\',10,5,env.unwrapped.device,0,30,1,1,\n        critic_use_pi=1,roi_keys=(\'gripper\',\'cube_a\',\'cube_b\',\'cube_c\')).to(env.unwrapped.device)\n    path=Path(cp_spec[\'path\'])\n    assert hashlib.sha256(path.read_bytes()).hexdigest()==cp_spec[\'sha256\']\n    checkpoint=torch.load(path,map_location=\'cpu\',weights_only=False)\n    policy.load_state_dict(checkpoint[\'agent\'],strict=True)\n    assert policy.uses_release_history and checkpoint[\'model_step\']==cp_spec[\'step\']\n    assert tensor_digest(policy.state_dict())==cp_spec[\'model\']\n    policy.eval()\n    return policy\n\ndef rollout(env,donor,suffix,seed,label):\n    torch.manual_seed(seed)\n    obs,info=env.reset(seed=seed,options={\'reconfigure\':True})\n    u=env.unwrapped\n    info=annotate(u,info)\n    assert (obs[\'state\'][:,:7]-obs[\'state\'][:,8:15]).abs().max()<.01 and not obs[\'state\'][:,22].any()\n    init=[hashlib.sha256(im.tobytes()).hexdigest() for im in obs[\'rgb_0\'].cpu().numpy()]\n    red,blue,green=u.physical_a,u.physical_b,u.cube_c\n    active=torch.ones(32,device=u.device,dtype=torch.bool)\n    run=torch.zeros((32,6),device=u.device,dtype=torch.long)\n    first=torch.zeros_like(run)\n    thresholds=torch.tensor([3,10,10,3,10,20],device=u.device)\n    fields=[\'active\',\'lower\',\'held\',\'bottom\',\'xy\',\'z\',\'top_pose\',\'top_load\',\'good\',\'success\',\'jaw\',\'jaw_clear\']\n    events={}\n    traces=[]\n    actions=[]\n    with torch.no_grad():\n        for t in range(1,301):\n            inputs={k:obs[k] for k in (\'state\',\'rgb_0\')}\n            priv=info[\'full_private_state\']\n            native=donor.get_action(inputs,priv,deterministic=True,alpha=0.)\n            switched=(first[:,4]>0)&active\n            entering=switched&(first[:,4]==t-1)\n            for i in torch.where(entering)[0].tolist():\n                events[i]=dict(t=t,rgb=hashlib.sha256(obs[\'rgb_0\'][i].cpu().numpy().tobytes()).hexdigest(),\n                    state=obs[\'state\'][i].tolist(),poses=priv[i,:28].tolist(),donor_action=native[i].tolist())\n            action=native\n            if switched.any():\n                learned=suffix.get_action(inputs,priv,deterministic=True,alpha=0.)\n                action=torch.where(switched[:,None],learned,native)\n            actions.append(action.cpu().numpy().copy())\n            obs,_,term,trunc,info=env.step(action)\n            info=annotate(u,info)\n            table=u._compute_contact_mask(u.gripper_links,u.table_scene.table)\n            rg=u.agent.is_grasping(red)&~table\n            gg=u.agent.is_grasping(green)&~table\n            red_high=bottom_clearance(red.pose,.020)>.04\n            bottom=bottom_clearance(green.pose,.015)\n            lower=info[\'phase_current\']&(u.scene.get_pairwise_contact_forces(red,blue).norm(dim=1)>.05)\n            top_load=u.scene.get_pairwise_contact_forces(green,red).norm(dim=1)>.05\n            jaw_clear=~u._compute_contact_mask(u.gripper_links,green)\n            lower_finished=lower&(first[:,2]>0)\n            good=lower_finished&top_load&info[\'good_current\']\n            flags=torch.stack([rg,rg&red_high,(first[:,1]>0)&lower,lower_finished&gg,\n                lower_finished&gg&(bottom>.04),(first[:,4]>0)&good],dim=1)\n            run=torch.where(active[:,None]&flags,run+1,0)\n            first=torch.where((first==0)&(run>=thresholds),t,first)\n            offset=green.pose.p-u._stack_pairs.ca._compute_stack_target_pos()\n            traces.append(torch.stack([active,lower,gg,bottom,offset[:,:2].norm(dim=1),offset[:,2],info[\'ca_current\'],\n                top_load,info[\'good_current\'],info[\'success\'],action[:,7],jaw_clear],dim=1).cpu().numpy().copy())\n            active&=~(term.bool()|trunc.bool())\n    path=art/(\'held_%s_%d.npz\'%(label,seed))\n    np.savez_compressed(path,fields=fields,values=np.stack(traces),issued=np.stack(actions))\n    values=np.stack(traces)\n    done=int(((first[:,5]>0).cpu().numpy()&((values[:,:,fields.index(\'active\')]>.5)&(values[:,:,fields.index(\'success\')]>.5)).any(0)).sum())\n    return dict(seed=seed,label=label,episodes=32,success=done,initial_rgb=init,first=first.tolist(),events=events,trace=path.name,\n                sha=hashlib.sha256(path.read_bytes()).hexdigest())\n\nenv=make_env()\ntry:\n    obs,_=env.reset(seed=1)\n    policies={k:frozen_policy(env,obs,v) for k,v in spec[\'learners\'].items()}\n    cp=torch.load(spec[\'learners\'][\'donor\'][\'path\'],map_location=\'cpu\',weights_only=False)\n    restore((cp[\'rng_python\'],cp[\'rng_numpy\'],cp[\'rng_torch\'],cp[\'rng_cuda\']))\n    del cp\n    rep=dict(models=spec[\'learners\'],training_steps=0,optimizer_steps=0,scenes=[])\n    for seed in spec[\'seeds\']:\n        same=rng_state()\n        for label in (\'old\',\'new\'):\n            restore(same)\n            rep[\'scenes\'].append(rollout(env,policies[\'donor\'],policies[label],seed,label))\n            staging=art/\'REPORT.pending\'\n            staging.write_text(json.dumps(rep,allow_nan=False))\n            staging.replace(art/\'REPORT.json\')\n    assert sum(s[\'episodes\'] for s in rep[\'scenes\'])==512\n    assert all(tensor_digest(p.state_dict())==spec[\'learners\'][key][\'model\'] for key,p in policies.items())\nfinally:\n    env.close()\n    torch.cuda.synchronize()\n(art/\'TEARDOWN_READY.json\').write_text(json.dumps(dict(done=True)))\nos._exit(0)\n'
adapter=write('adapter.py','"""Enter one verified evaluation through the canonical short-job dispatcher."""\nfrom pathlib import Path\nimport argparse\nimport json\nimport os\nimport runpy\nimport subprocess\nimport sys\nimport time\n\nfrom short_eval_2222 import load_bound_spec, PROTOCOL_FIELDS\nfrom short_eval_dispatch import CONTRACT, sha\n\np=argparse.ArgumentParser()\np.add_argument(\'--launch\',required=True)\np.add_argument(\'--spec\',required=True)\nargs=p.parse_args()\nrow=json.loads(Path(args.launch).read_bytes())\nspec=load_bound_spec(row)\nwork=Path(__file__).resolve().parent\nart=work/\'artifacts\'\nassert row[\'workdir\']==str(work) and Path(args.spec)==work/\'SPEC.json\'\nparent=Path(\'/proc\',str(os.getppid()),\'cmdline\').read_bytes()\nassert b\'ops14c_dispatcher.py\' in parent and b\'--worker\' in parent\nassert not row.get(\'shared_with\') and row[\'gpu\']==1\ndevice=os.environ[\'CUDA_VISIBLE_DEVICES\']\nassert device==row[\'gpu_uuid\']\nused,util=(int(x.strip()) for x in subprocess.check_output([\'nvidia-smi\',\'--id=\'+device,\'--query-gpu=memory.used,utilization.gpu\',\'--format=csv,noheader,nounits\'],text=True).split(\',\'))\nassert used<=2048 and util<=10\nassert not subprocess.check_output([\'nvidia-smi\',\'--id=\'+device,\'--query-compute-apps=pid\',\'--format=csv,noheader,nounits\'],text=True).strip()\nwith (art/\'CLAIM.json\').open(\'x\') as f:\n    json.dump(dict(id=row[\'id\'],pid=os.getpid(),at=time.time(),gpu=row[\'gpu\'],used=used,util=util),f)\nimport torch\nfrom short_eval_entry import zero_updates\nstarted=time.time()\nprior=sys.argv\ntry:\n    sys.argv=[spec[\'native_entry\']]+spec[\'native_argv\']\n    with zero_updates(torch):\n        runpy.run_path(spec[\'native_entry\'],run_name=\'__main__\')\nfinally:\n    sys.argv=prior\nreport=json.loads(Path(spec[\'native_report\']).read_bytes())\nexpected={k:row[k] for k in PROTOCOL_FIELDS}\nassert all(report.get(k)==v for k,v in expected.items())\nassert report[\'passed\'] and report[\'env_closed\'] and report[\'cuda_synchronized\']\nassert report[\'episodes\']==row[\'evaluation_episodes\'] and report[\'optimizer_steps\']==report[\'training_steps\']==0\nassert sha(row[\'checkpoint\'])==row[\'checkpoint_sha256\']\nreceipt=dict(**expected,schema_version=CONTRACT,id=row[\'id\'],passed=True,started=started,finished=time.time(),\n             executor_pids=[os.getpid()],episodes=report[\'episodes\'],native_report=spec[\'native_report\'],native_report_sha256=sha(spec[\'native_report\']))\ntmp=Path(row[\'evaluation_receipt\']+\'.pending\')\ntmp.write_text(json.dumps(receipt))\ntmp.replace(row[\'evaluation_receipt\'])\nsys.stdout.flush()\nsys.stderr.flush()\nos._exit(0)\n')
finish="""protocol=json.loads((work/'PROTOCOL.json').read_bytes())
native=dict(protocol,passed=True,episodes=sum(s['episodes'] for s in rep['scenes']),
            successes=sum(s['success'] for s in rep['scenes']),env_closed=True,cuda_synchronized=True)
assert native['episodes']==protocol['evaluation_episodes']
(art/'NATIVE_REPORT.json').write_text(json.dumps(native,allow_nan=False))
"""
assert native_code.count('os._exit(0)')==1
native=write('native_replay.py',native_code.replace('os._exit(0)',finish).replace('with torch.inference_mode():','with torch.no_grad():'))
compile(native.read_text(),str(native),'exec')
compile(adapter.read_text(),str(adapter),'exec')
assert sha(cp)==recipe['weights_sha256'] and recipe['task']==str(D)
env={k:v.replace(str(D),str(W)) for k,v in source['env'].items() if not k.startswith('STACK')}
env['PYTHONPATH']=':'.join([str(W),str(Q),str(D),source['env']['PYTHONPATH']])
for k,v in env.items():
    if v.startswith(str(W)+'/') and ':' not in v:
        Path(v).mkdir(parents=True,exist_ok=True)
version='Tower-released-roles-green-postlift-stack-v1'
method='Equal 20M-step frozen policies from the same real green lifts. The new policy controls all prior actions from HOME; after lift, compare old and new native arm and jaw.'
protocol=dict(task='Tower',task_version=version,method=method,seed=1,checkpoint_sha256=sha(cp),evaluation_episodes=2*32*len(recipe['seeds']),max_episode_steps=300,scene_seeds=recipe['seeds'],deterministic=True,success_metric='full released supported tower for 20 controls after matched real lift under a common learned prefix',training_steps=0,optimizer_steps=0)
source_files=additional+[D/'TRAIN_ENV.json',D/'TRAIN_CONFIG.json',D/'full_task_factory.py',D/'full_training_bridge.py',D/'model_runtime.py',D/'lift_quality.py',D/'full_private_bridge.py',D/'artifacts/native/NATIVE_REWARD_GATE.json']
if observer is not None:
    source_files.append(observer)
protocol_file=record('PROTOCOL.json',dict(**protocol,same_version_sources=[str(x) for x in source_files]))
resource=record('RESOURCE.json',dict(task_version=version,measured_peak_mib=source['measured_peak_mib'],source=str(D/'row.json'),note='Measured peak carried by the running same-version native training-and-evaluation recipe'))
code="import torch,json,sys;from model_runtime import tensor_digest,load_model_source;from lift_quality import Quality;from full_task_factory import install;d=torch.load(sys.argv[1],map_location='cpu',weights_only=False,mmap=True);print(json.dumps(dict(model=tensor_digest(d['agent']),step=d['model_step'],cpu=not torch.cuda.is_available())))"
p=subprocess.run([py,'-B','-c',code,str(cp)],cwd=D,env=dict(os.environ,**{**env,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}),capture_output=True,text=True,timeout=90)
assert p.returncode==0,p.stderr[-1000:]
doc=json.loads(p.stdout.strip().splitlines()[-1])
assert doc['step']==IT*12288 and doc['cpu'] and (not ev or doc['model']==ev['model_digest'])
recipe['model_digest']=doc['model']
recipe_file=record('recipe.json',recipe)
runtime=record('RUNTIME.json',dict(task_version=version,python=py,passed=True,preflight=doc))
spec=record('SPEC.json',dict(native_entry=str(native),native_entry_sha256=sha(native),evaluation_protocol_sha256=sha(protocol_file),native_argv=[],native_report=str(A/'NATIVE_REPORT.json')))
pins={str(f):sha(f) for f in [cp,recipe_file,adapter,native,protocol_file,resource,runtime,spec,D/'row.json',*source_files,*[Q/x for x in ('short_eval_2222.py','short_eval_dispatch.py','short_eval_entry.py')]]}
for name,expected in json.loads((D/'SOURCE_SHA256.json').read_bytes()).items():
    if name.endswith('.py'):
        path=D/name
        assert sha(path)==expected,name
        pins[str(path)]=expected
row=dict(**protocol,id=job,workdir=str(W),queue_root=str(Q),artifact_dir=str(A),kind='authorized-evaluation',evaluation_contract='short-evaluation-v1',scheduler_contract='ops14c-short-evaluation-v1',priority=90,priority_tier_requested=2,dependencies=[],training_job=False,require_empty_gpu=True,allowed_gpus=[1],preferred_gpu=1,automatic_retry=False,guard_retry=True,python=py,adapter_entry=str(adapter),native_entry=str(native),evaluation_spec=str(spec),evaluation_protocol=str(protocol_file),evaluation_protocol_sha256=sha(protocol_file),resource_evidence=str(resource),runtime_evidence=str(runtime),evaluation_receipt=str(A/'EVALUATION_RECEIPT.json'),measured_peak_mib=source['measured_peak_mib'],checkpoint=str(cp),log=str(A/'native.log'),supervisor_log=str(A/'supervisor.log'),transfer_manifest=pins,env=env,max_runtime_seconds=3300,output_ceiling_bytes=180000000,authorization=dict(authorized=True,evidence='User requested Tower evaluation and video on an idle GPU, and asked to continue monitoring the same long run.'),status='queued')
row['command']=[py,'-B','-u',str(adapter),'--launch',str(Q/(job+'.launch.json')),'--spec',str(spec)]
record('row.prepared.json',row)
with (Q/'queue.lock').open('a') as lock,(Path(dispatcher.C['lease_root'])/'.unified_queue_allocation.lock').open('a') as allocation:
    fcntl.flock(lock,fcntl.LOCK_EX);fcntl.flock(allocation,fcntl.LOCK_EX)
    path=Q/'queue.jsonl';raw=path.read_bytes();rows=[json.loads(l) for l in raw.splitlines() if l]
    existing=next((r for r in rows if r['id']==job),None)
    if existing:
        status=existing['status']
    else:
        errors=admission_errors(row,str(Q));assert not errors,errors
        assert dispatcher.verified(row)
        args=['nvidia-smi','--id=1']
        uuid,total,used,free,util=dispatcher.command(args+['--query-gpu=uuid,memory.total,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits']).split(',')
        uuid=uuid.strip()
        empty=int(used)<=2048 and int(util)<=10 and not dispatcher.active_leases(1,uuid) and not dispatcher.command(args+['--query-compute-apps=pid','--format=csv,noheader,nounits']).strip()
        status='occupied'
        if empty and dispatcher.storage_ok() and shutil.disk_usage(W).free>400000000:
            assert dispatcher.admission(dict(row),1,uuid,int(total),int(free),[])[0]
            assert raw.endswith(b'\n')
            tmp=Q/(job+'.enqueue.tmp')
            tmp.write_bytes(raw+json.dumps(row,sort_keys=True).encode()+b'\n')
            os.replace(tmp,path)
            status='queued'
print(json.dumps(dict(id=job,status=status,priority=90,gpu=1,episodes=protocol['evaluation_episodes'])))
