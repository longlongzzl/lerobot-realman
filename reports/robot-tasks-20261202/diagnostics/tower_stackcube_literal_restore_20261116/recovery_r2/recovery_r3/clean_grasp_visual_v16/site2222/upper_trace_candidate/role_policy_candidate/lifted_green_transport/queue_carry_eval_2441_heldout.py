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
IT=2441
group='heldout'
BASE=Path('/data4/py')
D=BASE/'codex_tower_green_postlift_stack_s1_2222_20261126_r1'
job='eval_tower_green_postlift_2441_heldout_2222_20261126'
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
native_code='"""Replay a saved PPO learner from HOME, score each lane, and film an actual episode."""\nfrom pathlib import Path\nimport hashlib\nimport importlib.util\nimport json\nimport os\nimport random\n\nimport gymnasium as gym\nimport imageio.v2 as imageio\nimport numpy as np\nimport sapien\nimport torch\nfrom mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper, Flatten_Multi_RGBDObservationWrapper\nfrom full_task_contract import ENV_ID\nfrom full_task_factory import install\nfrom full_private_bridge import annotate\nfrom lift_geometry import bottom_clearance\nfrom lift_quality import Quality\nfrom model_runtime import load_model_source, tensor_digest\nfrom physx_readonly_runtime import install as bind_physx\n\nwork = Path(__file__).resolve().parent\nart = work / \'artifacts\'\nspec = json.loads((work/\'recipe.json\').read_bytes())\ntask = Path(spec[\'task\'])\ndiscount_probe = None\nif \'discount_observer\' in spec:\n    path=Path(spec[\'discount_observer\'])\n    assert hashlib.sha256(path.read_bytes()).hexdigest()==spec[\'discount_observer_sha256\']\n    module_spec=importlib.util.spec_from_file_location(\'eval_stage_discount_observer\',path)\n    module=importlib.util.module_from_spec(module_spec)\n    module_spec.loader.exec_module(module)\n    discount_probe=module.LowerSupportDiscount()\nos.environ[\'TOWER4_RESET_AUDIT\'] = str(art/\'resets.jsonl\')\ntorch.set_num_threads(2)\ntorch.backends.cudnn.benchmark = False\ntorch.backends.cuda.matmul.allow_tf32 = False\ntorch.backends.cudnn.allow_tf32 = False\nrandom.seed(1)\nnp.random.seed(1)\ntorch.manual_seed(1)\nbind_physx(sapien.physx, spec[\'physx\'])\nsapien.render.set_imgui_ini_filename(str(work/\'cache/imgui.ini\'))\ninstall(task/\'inputs\')\n\ndef make_env():\n    cfg=json.loads((task/\'TRAIN_ENV.json\').read_bytes())\n    raw=gym.make(ENV_ID,num_envs=32,reconfiguration_freq=1,obs_mode=\'rgb+segmentation\',\n                 render_mode=\'rgb_array\',sim_backend=\'physx_cuda\',control_mode=\'pd_joint_target_delta_pos\',**cfg)\n    env=Flatten_Multi_RGBDObservationWrapper(raw,rgb=True,depth=False,state=True)\n    if isinstance(env.action_space,gym.spaces.Dict):\n        env=FlattenActionSpaceWrapper(env)\n    return env\n\ndef rank(scene,lane):\n    q=scene[\'physical_quality\']\n    lower,upper=q[\'placement10_flags\'][lane]\n    red_grip,green_grip=q[\'grasp3_flags\'][lane]\n    red_lift,green_lift=q[\'stable_lift4cm10_flags\'][lane]\n    first=scene[\'first_ticks\']\n    timeline=[first[k][lane] for k in (\'red_grasp3\',\'red_lift10\',\'carried_lower10\',\'carried_green_grasp3\',\'carried_green_lift10\',\'carried_full20\')]\n    ordered=scene[\'success_flags\'][lane] and all(timeline) and timeline==sorted(timeline)\n    return (ordered,scene[\'success_flags\'][lane],bool(first[\'carried_green_lift10\'][lane]),bool(first[\'carried_green_grasp3\'][lane]),\n            bool(first[\'carried_lower10\'][lane]),bool(first[\'full20\'][lane]),upper,bool(first[\'green_lift10\'][lane]),bool(first[\'green_grasp3\'][lane]),\n            q[\'placement_end_flags\'][lane][0],lower,red_lift,red_grip,-scene[\'nearest_held_goal_m\'][lane],-lane)\n\ndef rollout(env,model,seed):\n    torch.manual_seed(seed)\n    obs,info=env.reset(seed=seed,options={\'reconfigure\':True})\n    u=env.unwrapped\n    info=annotate(u,info)\n    active=torch.ones(32,device=u.device,dtype=torch.bool)\n    success=torch.zeros_like(active)\n    end=torch.full((32,),300,device=u.device,dtype=torch.long)\n    metric=Quality(32,u.device)\n    frames=[]\n    release_trace=[]\n    upper_trace=[]\n    first_actions=[]\n    high_counts=torch.zeros_like(end)\n    lengths={\'lower10\':10,\'green_grasp3\':3,\'green_lift10\':10,\'full20\':20}\n    lengths.update(red_grasp3=3,red_lift10=10,carried_lower10=10,carried_green_grasp3=3,carried_green_lift10=10,carried_full20=20)\n    streak={k:torch.zeros_like(end) for k in lengths}\n    first={k:torch.zeros_like(end) for k in lengths}\n    with torch.inference_mode():\n        for t in range(300):\n            if t%4==0:\n                frames.append(obs[\'rgb_0\'].cpu().numpy().copy())\n            action=model.get_action({k:obs[k] for k in (\'state\',\'rgb_0\')},info[\'full_private_state\'],deterministic=True,alpha=0)\n            if t==0:\n                first_actions=action.cpu().tolist()\n            if t:\n                pair=u._stack_pairs.ab\n                assert pair.cube_a is u.physical_a and pair.cube_b is u.physical_b\n                before=pair.evaluate()\n                offset=u.physical_a.pose.p-pair._compute_stack_target_pos()\n                force=u.scene.get_pairwise_contact_forces(u.physical_a,u.physical_b).norm(dim=-1)\n                release_trace.append(torch.stack([active,before[\'release_ready\'],before[\'is_cubeA_grasped\'],\n                    action[:,7],pair._compute_gripper_open_reward(),force,offset[:,:2].norm(dim=-1),\n                    offset[:,2],info[\'phase_current\']],dim=-1).cpu().numpy().copy())\n            else:\n                assert not u.agent.is_grasping(u.physical_a).any()\n            obs,_,term,trunc,info=env.step(action)\n            info=annotate(u,info)\n            metric.observe(u,active)\n            ab=u.scene.get_pairwise_contact_forces(u.physical_a,u.physical_b).norm(dim=-1)>.05\n            ca=u.scene.get_pairwise_contact_forces(u.cube_c,u.physical_a).norm(dim=-1)>.05\n            supported=info[\'phase_current\'] & ab\n            after_lower=(first[\'lower10\']>0) & supported\n            green=u.agent.is_grasping(u.cube_c) & ~u._compute_contact_mask(u.gripper_links,u.table_scene.table)\n            flags=dict(lower10=supported,green_grasp3=after_lower & green,\n                green_lift10=after_lower & green & (bottom_clearance(u.cube_c.pose,.015)>.04),\n                full20=after_lower & info[\'good_current\'] & ca)\n            carried_lower=(first[\'carried_lower10\']>0) & supported\n            flags.update(red_grasp3=metric.grasp_run[:,0]>0,red_lift10=metric.lift_run[:,0]>0,\n                         carried_lower10=(first[\'red_lift10\']>0) & supported,\n                         carried_green_grasp3=carried_lower & green,\n                         carried_green_lift10=carried_lower & flags[\'green_lift10\'],\n                         carried_full20=(first[\'carried_green_lift10\']>0) & flags[\'full20\'])\n            offset=u.cube_c.pose.p-u._stack_pairs.ca._compute_stack_target_pos()\n            target_xy=offset[:,:2].norm(dim=1)\n            clearance=bottom_clearance(u.cube_c.pose,.015)\n            upper_trace.append(torch.stack((active,supported,green,clearance,target_xy,offset[:,2],\n                info[\'ca_current\'],ca,info[\'good_current\'],action[:,7],info[\'ab_current\'],\n                u._compute_contact_mask(u.gripper_links,u.physical_a),u._compute_contact_mask(u.gripper_links,u.physical_b),\n                u._compute_contact_mask(u.gripper_links,u.table_scene.table)),dim=-1).cpu().numpy())\n            for key,threshold in lengths.items():\n                streak[key]=torch.where(active & flags[key],streak[key]+1,0)\n                first[key]=torch.where((first[key]==0) & (streak[key]>=threshold),t+1,first[key])\n            if discount_probe is not None:\n                actual=discount_probe.observe(u,info)\n                eligible=(first[\'lower10\']>0) & supported\n                expected=torch.where(eligible,.99,.95)\n                assert torch.equal(actual[active],expected[active])\n                high_counts+=(eligible & active).long()\n            done=term.bool()|trunc.bool()\n            finished=active & (done|(t==299))\n            success[finished]=info[\'success\'].bool()[finished]\n            end[finished]=t+1\n            active &= ~finished\n            if not bool(active.any()):\n                break\n    assert not active.any()\n    q=metric.result()\n    trace_path=art/(\'release_%d.npz\'%seed)\n    np.savez_compressed(trace_path,values=np.stack(release_trace),first_control=2,fields=np.array([\n        \'active\',\'ready_before\',\'held_before\',\'jaw_command\',\'physical_opening\',\'ab_force\',\'xy_error\',\n        \'z_error\',\'released_before\']))\n    scene=dict(seed=seed,episodes=32,success=int(success.sum()),success_flags=success.tolist(),\n               original_episode_end_steps=end.tolist(),physical_quality=q,first_actions=first_actions,\n               first_ticks={k:x.tolist() for k,x in first.items()},\n               verified_high_discount_ticks=high_counts.tolist() if discount_probe is not None else None,\n               release_trace=trace_path.name,release_trace_sha=hashlib.sha256(trace_path.read_bytes()).hexdigest(),\n               first_rgb_sha256=[hashlib.sha256(frame.tobytes()).hexdigest() for frame in frames[0]])\n    geometry=np.stack(upper_trace)\n    held=(geometry[:,:,0]>.5)&(geometry[:,:,1]>.5)&(geometry[:,:,2]>.5)\n    lifted_at=np.asarray(scene[\'first_ticks\'][\'carried_green_lift10\'])\n    held&=(lifted_at[None,:]>0)&(np.arange(1,len(held)+1)[:,None]>=lifted_at[None,:])\n    distance=np.hypot(geometry[:,:,4],geometry[:,:,5])\n    scene[\'nearest_held_goal_m\']=np.where(held,distance,1.).min(axis=0).tolist()\n    lane=max(range(32),key=lambda i:rank(scene,i))\n    path=art/(\'ppo_%d_lane%02d.mp4\'%(seed,lane))\n    with imageio.get_writer(str(path),fps=5,codec=\'libx264\',quality=8) as movie:\n        for t,frame in enumerate(frames):\n            if 4*t<int(end[lane]):\n                movie.append_data(frame[lane])\n    scene.update(clip=path.name,clip_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),lane=lane,\n                 clip_criteria=rank(scene,lane)[:-1],lane_controls=32*int(end.max()))\n    path=art/(\'upper_geometry_%d.npz\'%seed)\n    np.savez_compressed(path,values=np.stack(upper_trace),fields=[\'active\',\'supported\',\'grip\',\'clearance\',\'xy\',\'z\',\'top_pose\',\n        \'top_load\',\'good\',\'jaw\',\'base_pose\',\'red_contact\',\'blue_contact\',\'table_contact\'])\n    scene.update(upper_trace=path.name,upper_trace_sha=hashlib.sha256(path.read_bytes()).hexdigest())\n    return scene\n\nenv=make_env()\ntry:\n    obs,_=env.reset(seed=1)\n    net=load_model_source().Agent(\'softmax\',.2,env,{k:obs[k] for k in (\'rgb_0\',\'state\')},\'4\',10,5,\n        env.unwrapped.device,0,30,1,1,critic_use_pi=1,roi_keys=(\'gripper\',\'cube_a\',\'cube_b\',\'cube_c\')).to(env.unwrapped.device)\n    path=Path(spec[\'checkpoint\'])\n    assert hashlib.sha256(path.read_bytes()).hexdigest()==spec[\'weights_sha256\']\n    cp=torch.load(path,map_location=\'cpu\',weights_only=False)\n    assert cp[\'model_step\']==spec[\'iteration\']*12288\n    net.load_state_dict(cp[\'agent\'],strict=True)\n    if spec[\'group\']==\'fixed\':\n        random.setstate(cp[\'rng_python\'])\n        np.random.set_state(cp[\'rng_numpy\'])\n        torch.set_rng_state(cp[\'rng_torch\'])\n        torch.cuda.set_rng_state_all(cp[\'rng_cuda\'])\n    del cp\n    net.eval()\n    assert tensor_digest(net.state_dict())==spec[\'model_digest\'] and net.uses_phase_handoff and net.uses_release_history\n    report=dict(model=spec[\'model_digest\'],iteration=spec[\'iteration\'],train_steps=0,optimizer_updates=0,scenes=[])\n    for seed in spec[\'seeds\']:\n        scene=rollout(env,net,seed)\n        report[\'scenes\'].append(scene)\n        temp=art/\'REPORT.pending\'\n        temp.write_text(json.dumps(report,allow_nan=False))\n        temp.replace(art/\'REPORT.json\')\n    assert tensor_digest(net.state_dict())==spec[\'model_digest\']\n    (art/\'SIM_RESULT_VERIFIED.json\').write_text(json.dumps(dict(seeds=spec[\'seeds\'],weights_unchanged=True)))\nfinally:\n    env.close()\n    torch.cuda.synchronize()\n(art/\'TEARDOWN_READY.json\').write_text(json.dumps(dict(done=True)))\nos._exit(0)\n'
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
method='Deterministic frozen post-lift reward PPO from HOME, '+group+' scenes, ordered lower-to-upper physical scoring'
protocol=dict(task='Tower',task_version=version,method=method,seed=1,checkpoint_sha256=sha(cp),evaluation_episodes=32*len(recipe['seeds']),max_episode_steps=300,scene_seeds=recipe['seeds'],deterministic=True,success_metric='original episode-end simultaneous full tower',training_steps=0,optimizer_steps=0)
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
row=dict(**protocol,id=job,workdir=str(W),queue_root=str(Q),artifact_dir=str(A),kind='authorized-evaluation',evaluation_contract='short-evaluation-v1',scheduler_contract='ops14c-short-evaluation-v1',priority=90,priority_tier_requested=2,dependencies=[],training_job=False,require_empty_gpu=True,allowed_gpus=[1],preferred_gpu=1,automatic_retry=False,guard_retry=True,python=py,adapter_entry=str(adapter),native_entry=str(native),evaluation_spec=str(spec),evaluation_protocol=str(protocol_file),evaluation_protocol_sha256=sha(protocol_file),resource_evidence=str(resource),runtime_evidence=str(runtime),evaluation_receipt=str(A/'EVALUATION_RECEIPT.json'),measured_peak_mib=source['measured_peak_mib'],checkpoint=str(cp),log=str(A/'native.log'),supervisor_log=str(A/'supervisor.log'),transfer_manifest=pins,env=env,max_runtime_seconds=1800,output_ceiling_bytes=180000000,authorization=dict(authorized=True,evidence='User requested Tower evaluation and video on an idle GPU, and asked to continue monitoring the same long run.'),status='queued')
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
