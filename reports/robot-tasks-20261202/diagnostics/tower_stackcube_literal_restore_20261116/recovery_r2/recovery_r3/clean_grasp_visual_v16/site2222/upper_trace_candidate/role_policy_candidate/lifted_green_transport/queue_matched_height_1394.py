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
IT=1394
group='fixed'
BASE=Path('/data4/py')
D=BASE/'codex_tower_green_postlift_stack_s1_2222_20261126_r1'
job='eval_tower_height_contact_1394_2222_20261127'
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
observer=None
native_code='"""Replay a saved PPO learner from HOME, score each lane, and film an actual episode."""\nfrom pathlib import Path\nimport hashlib\nimport importlib.util\nimport json\nimport os\nimport random\n\nimport gymnasium as gym\nimport imageio.v2 as imageio\nimport numpy as np\nimport sapien\nimport torch\nfrom mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper, Flatten_Multi_RGBDObservationWrapper\nfrom full_task_contract import ENV_ID\nfrom full_task_factory import install\nfrom full_private_bridge import annotate\nfrom lift_geometry import bottom_clearance\nfrom lift_quality import Quality\nfrom model_runtime import load_model_source, tensor_digest\nfrom physx_readonly_runtime import install as bind_physx\n\nwork = Path(__file__).resolve().parent\nart = work / \'artifacts\'\nspec = json.loads((work/\'recipe.json\').read_bytes())\ntask = Path(spec[\'task\'])\ndiscount_probe = None\nif \'discount_observer\' in spec:\n    path=Path(spec[\'discount_observer\'])\n    assert hashlib.sha256(path.read_bytes()).hexdigest()==spec[\'discount_observer_sha256\']\n    module_spec=importlib.util.spec_from_file_location(\'eval_stage_discount_observer\',path)\n    module=importlib.util.module_from_spec(module_spec)\n    module_spec.loader.exec_module(module)\n    discount_probe=module.LowerSupportDiscount()\nos.environ[\'TOWER4_RESET_AUDIT\'] = str(art/\'resets.jsonl\')\ntorch.set_num_threads(2)\ntorch.backends.cudnn.benchmark = False\ntorch.backends.cuda.matmul.allow_tf32 = False\ntorch.backends.cudnn.allow_tf32 = False\nrandom.seed(1)\nnp.random.seed(1)\ntorch.manual_seed(1)\nbind_physx(sapien.physx, spec[\'physx\'])\nsapien.render.set_imgui_ini_filename(str(work/\'cache/imgui.ini\'))\ninstall(task/\'inputs\')\n\ndef make_env():\n    cfg=json.loads((task/\'TRAIN_ENV.json\').read_bytes())\n    raw=gym.make(ENV_ID,num_envs=32,reconfiguration_freq=1,obs_mode=\'rgb+segmentation\',\n                 render_mode=\'rgb_array\',sim_backend=\'physx_cuda\',control_mode=\'pd_joint_target_delta_pos\',**cfg)\n    env=Flatten_Multi_RGBDObservationWrapper(raw,rgb=True,depth=False,state=True)\n    if isinstance(env.action_space,gym.spaces.Dict):\n        env=FlattenActionSpaceWrapper(env)\n    return env\n\ndef rng_state():\n    return random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all()\n\n\ndef restore(state):\n    random.setstate(state[0])\n    np.random.set_state(state[1])\n    torch.set_rng_state(state[2])\n    torch.cuda.set_rng_state_all(state[3])\n\n\nimport pytorch_kinematics as pk\n\n\nclass VerticalCorrection:\n    def __init__(self,u):\n        self.u=u\n        self.chain=pk.build_serial_chain_from_urdf(Path(u.agent.urdf_path).read_bytes(),\'gripper_tcp\').to(device=u.device)\n        assert self.chain.get_joint_parameter_names()==list(u.agent.arm_joint_names)\n        self.base=u.agent.robot.pose.to_transformation_matrix()\n        test=self.base@self.chain.forward_kinematics(u.agent.robot.get_qpos()[:,:7]).get_matrix()\n        assert torch.allclose(test,u.agent.tcp.pose.to_transformation_matrix(),atol=1e-4,rtol=0)\n        self.limits=u.agent.robot.get_qlimits()[0,:7]\n        self.eye=torch.eye(6,device=u.device)\n\n    def calculate(self,action,target,gate,gap):\n        result=action.clone()\n        metrics=torch.zeros((len(gate),3),device=action.device)\n        if not gate.any():return result,metrics\n        ids=torch.where(gate)[0]\n        origin=target[ids]\n        old=action[ids,:7].clamp(-1,1)\n        planned=origin+.05*old\n        within=((planned>=self.limits[:,0])&(planned<=self.limits[:,1])).all(dim=1)\n        base=self.base[ids]\n        pose=base@self.chain.forward_kinematics(planned).get_matrix()\n        desired=self.u.agent.tcp.pose.p[ids,2]+.012-gap[ids]\n        dz=(desired-pose[:,2,3]).clamp(0,.005)\n        twist=torch.zeros((len(ids),6),device=action.device)\n        twist[:,:3]=base[:,2,:3]*dz[:,None]\n        jac=self.chain.jacobian(planned)\n        dq=(jac.transpose(1,2)@torch.linalg.solve(jac@jac.transpose(1,2)+.003**2*self.eye,twist[:,:,None]))[:,:,0]\n        lo=torch.maximum(self.limits[:,0],origin-.05)\n        hi=torch.minimum(self.limits[:,1],origin+.05)\n        room=torch.where(dq>0,hi-planned,planned-lo).clamp_min(0)\n        factor=torch.where(dq.abs()>1e-8,room/dq.abs().clamp_min(1e-8),1.).amin(dim=1).clamp(0,1)\n        next_q=planned+factor[:,None]*dq\n        next_pose=base@self.chain.forward_kinematics(next_q).get_matrix()\n        diff=next_pose[:,:3,3]-pose[:,:3,3]\n        xy=diff[:,:2].norm(dim=1)\n        rot=(pose[:,:3,:3]-next_pose[:,:3,:3]).square().sum((1,2)).sqrt()\n        good=within&(diff[:,2]>.0001)&(diff[:,2]<.0055)&(xy<=.0005)&(rot<=.01)\n        keep=ids[good]\n        result[keep,:7]=((next_q[good]-origin[good])/.05).clamp(-1,1)\n        metrics[keep]=torch.stack([diff[good,2],xy[good],rot[good]],1)\n        assert torch.equal(result[:,7],action[:,7])\n        return result,metrics\n\n\ndef rollout(env,net,seed,assist):\n    torch.manual_seed(seed)\n    obs,info=env.reset(seed=seed,options={\'reconfigure\':True})\n    u=env.unwrapped\n    info=annotate(u,info)\n    correct=VerticalCorrection(u)\n    red,blue,green=u.physical_a,u.physical_b,u.cube_c\n    assert (obs[\'state\'][:,:7]-obs[\'state\'][:,8:15]).abs().max()<.01 and not obs[\'state\'][:,22].any()\n    active=torch.ones(32,dtype=torch.bool,device=u.device)\n    counts=torch.zeros((32,5),dtype=torch.long,device=u.device)\n    times=torch.zeros_like(counts)\n    eligible=torch.zeros_like(active)\n    changed=torch.zeros_like(active)\n    thresholds=torch.tensor([10,10,3,10,20],device=u.device)\n    start_rgb=[hashlib.sha256(x.tobytes()).hexdigest() for x in obs[\'rgb_0\'].cpu().numpy()]\n    records={}\n    trace=[]\n    fields=[\'active\',\'red_lift\',\'supported\',\'green_grip\',\'green_bottom\',\'xy\',\'z\',\'top_pose\',\'top_load\',\'good\',\'success\',\'reward\',\n            \'jaw\',\'vertical_target_add\',\'horizontal_target_error\',\'rotation_error\',\'green_x\',\'green_y\',\'green_z\',\'tcp_x\',\'tcp_y\',\'tcp_z\',\'red_x\',\'red_y\',\'red_z\',\'blue_x\',\'blue_y\',\'blue_z\',\'base_pose\',\'green_red_N\',\'red_up_z\']\n    with torch.no_grad():\n        for t in range(1,301):\n            mu=net.get_action({\'state\':obs[\'state\'],\'rgb_0\':obs[\'rgb_0\']},info[\'full_private_state\'],deterministic=True,alpha=0.)\n            arm_target=u.agent.controller.controllers[\'arm\']._target_qpos\n            assert torch.allclose(arm_target,obs[\'state\'][:,8:15],rtol=0,atol=1e-5)\n            error=green.pose.p-red.pose.p\n            error[:,2]-=.035\n            gate=eligible&active&(times[:,3]>0)&(error[:,:2].norm(dim=1)>.020)\n            alt,c=correct.calculate(mu,arm_target,gate,error[:,2])\n            pick=(c[:,0]>0)&~changed\n            if pick.any():\n                physical=torch.cat([red.pose.raw_pose,blue.pose.raw_pose,green.pose.raw_pose,u.agent.tcp.pose.raw_pose],dim=1)\n                for i in torch.where(pick)[0].tolist():\n                    records[i]=dict(t=t,original_action=mu[i].tolist(),state=obs[\'state\'][i].tolist(),poses=physical[i].tolist(),\n                        rgb=hashlib.sha256(obs[\'rgb_0\'][i].cpu().numpy().tobytes()).hexdigest())\n                changed|=pick\n            action=alt if assist else mu\n            obs,paid,term,trunc,info=env.step(action)\n            info=annotate(u,info)\n            table=u._compute_contact_mask(u.gripper_links,u.table_scene.table)\n            supported=info[\'phase_current\']&(u.scene.get_pairwise_contact_forces(red,blue).norm(dim=1)>.05)\n            red_lift=u.agent.is_grasping(red)&~table&(bottom_clearance(red.pose,.020)>.04)\n            grip=u.agent.is_grasping(green)&~table\n            bottom=bottom_clearance(green.pose,.015)\n            load=u.scene.get_pairwise_contact_forces(green,red).norm(dim=1)>.05\n            after_lower=supported&(times[:,1]>0)\n            flags=torch.stack([red_lift,supported&(times[:,0]>0),after_lower&grip,after_lower&grip&(bottom>.04),\n                               after_lower&info[\'good_current\']&load&(times[:,3]>0)],dim=1)\n            counts=torch.where(active[:,None]&flags,counts+1,0)\n            times=torch.where((times==0)&(counts>=thresholds),t,times)\n            eligible=after_lower&grip\n            error=green.pose.p-u._stack_pairs.ca._compute_stack_target_pos()\n            sample=torch.cat([torch.stack([active,red_lift,supported,grip,bottom,error[:,:2].norm(dim=1),error[:,2],info[\'ca_current\'],\n                load,info[\'good_current\'],info[\'success\'],paid,action[:,7]],1),c,green.pose.p,u.agent.tcp.pose.p,red.pose.p,blue.pose.p,torch.stack([info[\'ab_current\'],u.scene.get_pairwise_contact_forces(green,red).norm(dim=1),1-2*red.pose.q[:,1:3].square().sum(1)],dim=1)],dim=1)\n            trace.append(sample.cpu().numpy().copy())\n            active&=~(term.bool()|trunc.bool())\n    path=art/(\'height_%d_%d.npz\'%(seed,assist))\n    np.savez_compressed(path,values=np.stack(trace),fields=fields)\n    success=int(((times[:,4]>0).cpu().numpy() & ((np.stack(trace)[:,:,fields.index(\'success\')]>.5)&(np.stack(trace)[:,:,fields.index(\'active\')]>.5)).any(0)).sum())\n    return dict(seed=seed,assist=assist,episodes=32,success=success,records=records,initial_rgb=start_rgb,first=times.tolist(),trace=path.name,\n                sha=hashlib.sha256(path.read_bytes()).hexdigest())\n\nenv=make_env()\ntry:\n    obs,_=env.reset(seed=1)\n    net=load_model_source().Agent(\'softmax\',.2,env,{k:obs[k] for k in (\'state\',\'rgb_0\')},\'4\',10,5,\n        env.unwrapped.device,0,30,1,1,critic_use_pi=1,roi_keys=(\'gripper\',\'cube_a\',\'cube_b\',\'cube_c\')).to(env.unwrapped.device)\n    weight=Path(spec[\'checkpoint\'])\n    assert hashlib.sha256(weight.read_bytes()).hexdigest()==spec[\'weights_sha256\']\n    cp=torch.load(weight,map_location=\'cpu\',weights_only=False)\n    net.load_state_dict(cp[\'agent\'],strict=True)\n    net.eval()\n    assert net.uses_release_history and tensor_digest(net.state_dict())==spec[\'model_digest\']\n    restore((cp[\'rng_python\'],cp[\'rng_numpy\'],cp[\'rng_torch\'],cp[\'rng_cuda\']))\n    del cp\n    report=dict(model=spec[\'model_digest\'],training_steps=0,optimizer_steps=0,scenes=[])\n    for seed in spec[\'seeds\']:\n        same=rng_state()\n        for assist in (False,True):\n            restore(same)\n            report[\'scenes\'].append(rollout(env,net,seed,assist))\n            tmp=art/\'REPORT.pending\'\n            tmp.write_text(json.dumps(report,allow_nan=False))\n            tmp.replace(art/\'REPORT.json\')\n    assert tensor_digest(net.state_dict())==spec[\'model_digest\'] and sum(s[\'episodes\'] for s in report[\'scenes\'])==512\nfinally:\n    env.close()\n    torch.cuda.synchronize()\n(art/\'TEARDOWN_READY.json\').write_text(json.dumps(dict(done=True)))\nos._exit(0)\n'
adapter=write('adapter.py','"""Enter one verified evaluation through the canonical short-job dispatcher."""\nfrom pathlib import Path\nimport argparse\nimport json\nimport os\nimport runpy\nimport subprocess\nimport sys\nimport time\n\nfrom short_eval_2222 import load_bound_spec, PROTOCOL_FIELDS\nfrom short_eval_dispatch import CONTRACT, sha\n\np=argparse.ArgumentParser()\np.add_argument(\'--launch\',required=True)\np.add_argument(\'--spec\',required=True)\nargs=p.parse_args()\nrow=json.loads(Path(args.launch).read_bytes())\nspec=load_bound_spec(row)\nwork=Path(__file__).resolve().parent\nart=work/\'artifacts\'\nassert row[\'workdir\']==str(work) and Path(args.spec)==work/\'SPEC.json\'\nparent=Path(\'/proc\',str(os.getppid()),\'cmdline\').read_bytes()\nassert b\'ops14c_dispatcher.py\' in parent and b\'--worker\' in parent\nassert not row.get(\'shared_with\') and row[\'gpu\']==1\ndevice=os.environ[\'CUDA_VISIBLE_DEVICES\']\nassert device==row[\'gpu_uuid\']\nused,util=(int(x.strip()) for x in subprocess.check_output([\'nvidia-smi\',\'--id=\'+device,\'--query-gpu=memory.used,utilization.gpu\',\'--format=csv,noheader,nounits\'],text=True).split(\',\'))\nassert used<=2048 and util<=10\nassert not subprocess.check_output([\'nvidia-smi\',\'--id=\'+device,\'--query-compute-apps=pid\',\'--format=csv,noheader,nounits\'],text=True).strip()\nwith (art/\'CLAIM.json\').open(\'x\') as f:\n    json.dump(dict(id=row[\'id\'],pid=os.getpid(),at=time.time(),gpu=row[\'gpu\'],used=used,util=util),f)\nimport torch\nfrom short_eval_entry import zero_updates\nstarted=time.time()\nprior=sys.argv\ntry:\n    sys.argv=[spec[\'native_entry\']]+spec[\'native_argv\']\n    with zero_updates(torch):\n        runpy.run_path(spec[\'native_entry\'],run_name=\'__main__\')\nfinally:\n    sys.argv=prior\nreport=json.loads(Path(spec[\'native_report\']).read_bytes())\nexpected={k:row[k] for k in PROTOCOL_FIELDS}\nassert all(report.get(k)==v for k,v in expected.items())\nassert report[\'passed\'] and report[\'env_closed\'] and report[\'cuda_synchronized\']\nassert report[\'episodes\']==row[\'evaluation_episodes\'] and report[\'optimizer_steps\']==report[\'training_steps\']==0\nassert sha(row[\'checkpoint\'])==row[\'checkpoint_sha256\']\nreceipt=dict(**expected,schema_version=CONTRACT,id=row[\'id\'],passed=True,started=started,finished=time.time(),\n             executor_pids=[os.getpid()],episodes=report[\'episodes\'],native_report=spec[\'native_report\'],native_report_sha256=sha(spec[\'native_report\']))\ntmp=Path(row[\'evaluation_receipt\']+\'.pending\')\ntmp.write_text(json.dumps(receipt))\ntmp.replace(row[\'evaluation_receipt\'])\nsys.stdout.flush()\nsys.stderr.flush()\nos._exit(0)\n')
finish="""protocol=json.loads((work/'PROTOCOL.json').read_bytes())
native=dict(protocol,passed=True,episodes=sum(s['episodes'] for s in report['scenes']),
            successes=sum(s['success'] for s in report['scenes']),env_closed=True,cuda_synchronized=True)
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
method='Compare frozen native HOME actions to a bounded upward correction only after an actual green lift; measure low side contacts and red displacement for matched starts'
protocol=dict(task='Tower',task_version=version,method=method,seed=1,checkpoint_sha256=sha(cp),evaluation_episodes=2*32*len(recipe['seeds']),max_episode_steps=300,scene_seeds=recipe['seeds'],deterministic=True,success_metric='ordered, released and supported full tower for 20 controls in each native or assisted arm',training_steps=0,optimizer_steps=0)
source_files=[D/'TRAIN_ENV.json',D/'TRAIN_CONFIG.json',D/'full_task_factory.py',D/'full_training_bridge.py',D/'model_runtime.py',D/'lift_quality.py',D/'full_private_bridge.py',D/'artifacts/native/NATIVE_REWARD_GATE.json']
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
