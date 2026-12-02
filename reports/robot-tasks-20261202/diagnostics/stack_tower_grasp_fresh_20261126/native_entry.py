"""One-shot qualification entry. Must be run by the existing canonical worker."""
import os,sys,json,time,hashlib,subprocess,traceback
from pathlib import Path
R=Path(__file__).resolve().parent
RUN=R/'artifacts'
RUN.mkdir(exist_ok=True)
COUNTS=dict(constructor_attempts=0,reset_attempts=0,control_attempts=0,optimizer_updates=0)
os.environ.update(STACK_GRIPPER='abs',STACK_LIGHT='std',STACK_LOG=str(RUN/'iterations.jsonl'))
sys.path[:0]=[str(R),str(R/'env/source'),str(R/'env/scripts')]

def write(name,data):
    p=RUN/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(data,indent=2));t.replace(p)

def yield_check():
    request=Path(os.environ.get('STACK_ABS_HOME_QUEUE_ROOT','/data4/py/claude_queue'))/(os.environ['STACK_ABS_HOME_JOB_ID']+'.yield.json')
    if request.exists():
        raise RuntimeError('canonical peer throughput/resource yield requested; native probe terminates without retry')

def main():
    import math
    import torch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    import task_patch
    import material_patch_train
    if os.environ.get('STACK_ABS_HOME_UNIFIED_RUNTIME')=='1':
        import runtime_install
        env_id=runtime_install.install(R/'inputs/train_bank.pt')
    else:
        import v44_entrypoint,std_patch,abs_gripper
        v44_entrypoint.install();std_patch.install();material_patch_train.install();abs_gripper.install()
        cls=sys.modules['stack_cube_5cm_v44_source'].RM75StackCubeEnv
        task_patch.install(cls,R/'inputs/train_bank.pt')
        env_id='RM75StackCube-v1'
    cls=sys.modules['stack_cube_5cm_v44_source'].RM75StackCubeEnv
    original_sample=cls._sample_one_light
    elevations=[]
    def observed_light(self):
        values=original_sample(self)
        elevations.append(math.degrees(math.asin(-float(values[1][2]))))
        return values
    cls._sample_one_light=observed_light
    import gymnasium as gym
    cfg=json.loads((R/'env_kwargs.json').read_text())
    COUNTS['constructor_attempts']+=1;write('COUNTS.json',COUNTS)
    env=gym.make(env_id,num_envs=128,obs_mode='rgb+segmentation',
                 render_mode='rgb_array',sim_backend='physx_cuda',
                 control_mode='pd_joint_target_delta_pos',max_episode_steps=320,**cfg)
    u=env.unwrapped
    u._new_curriculum=True
    g=u.agent.controller.controllers['gripper'].config
    actual={k:getattr(g,k) for k in ['use_delta','use_target','normalize_action','lower','upper']}
    assert actual==dict(use_delta=False,use_target=False,normalize_action=True,lower=0.,upper=.91),actual
    rows=[];peak=0
    material_readbacks=[]
    camera_offsets=[]
    fovs=[]
    robot_rotations=[]
    for i in range(8):
        yield_check()
        COUNTS['reset_attempts']+=1;write('COUNTS.json',COUNTS)
        obs,info=env.reset(seed=20261111+i,options={'reconfigure':True})
        if os.environ.get('STACK_ABS_HOME_UNIFIED_RUNTIME')=='1':
            from mani_skill.vector.wrappers import gymnasium as vector
            actual_private=vector.get_infos(env.spec.id,info)
            expected_private=torch.cat([info['cubeA_pose'],info['cubeB_pose'],info['tcp_pose']],-1)
            assert actual_private is not None and actual_private.shape==(128,21)
            assert torch.equal(actual_private,expected_private)
        counts=task_patch.validate_native_starts(u,info)
        materials=material_patch_train.readback(u)
        assert all(.3-1e-6<=p['roughness']<=.9+1e-6 and 0<=p['specular']<=1
                   for group in materials.values() for p in group)
        assert all(parts or name=='camera_mount' for name,parts in materials.items())
        material_readbacks.append(materials)
        offsets=(u.camera_mount.pose.p-torch.as_tensor(cfg['base_camera_settings']['pos'],device=u.device))
        camera_offsets.append(offsets.detach().cpu())
        robot_rotations.extend(u.agent.robot.pose.q.detach().cpu().tolist())
        assert list(u._sensors)==['base_camera']
        sensor=u._sensors['base_camera']
        sensor_config=getattr(sensor,'config',None)
        if sensor_config is None:
            sensor_config=u._sensor_configs['base_camera']
        fovs.append(float(sensor_config.fov))
        gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
        used=sum(int(l.split(',')[1]) for l in gpu.splitlines() if l.split(',')[0].strip()==str(os.getpid()))
        peak=max(peak,used)
        row=dict(seed=20261111+i,counts=counts,process_mib=used,
                 empty_min_closure=float((u.agent.robot.get_qpos()[:,[7,9]].amin(-1)/.91)[u._start_kind==1].min()),
                 placed_min_home_l2=float(info['home_actual_l2'][u._start_kind==2].min()))
        rows.append(row);write('preflight_progress.json',dict(rows=rows,optimizer_updates=0))
    cls._sample_one_light=original_sample
    offsets=torch.cat(camera_offsets)
    assert offsets.shape==(1024,3)
    min_offsets=offsets.amin(0).tolist()
    max_offsets=offsets.amax(0).tolist()
    assert all(-.013<=lo<-.012 and .012<hi<=.013 for lo,hi in zip(min_offsets,max_offsets)),(min_offsets,max_offsets)
    assert len(elevations)>=64 and all(29.999<=p<=90.001 for p in elevations),elevations
    fov_center=cfg['base_camera_settings']['fov']
    assert all(abs(value-fov_center)<=math.radians(2.001) for value in fovs),fovs
    assert len(set(fovs))>=3,fovs
    yaw_target=torch.tensor([2**-.5,0.,0.,2**-.5])
    rot=torch.tensor(robot_rotations)
    assert ((rot-yaw_target).norm(dim=-1).minimum((rot+yaw_target).norm(dim=-1))<1e-3).all()
    changes={}
    for name in material_readbacks[0]:
        parts=[group[name] for group in material_readbacks]
        changes[name]=len({hashlib.sha256(json.dumps(group,sort_keys=True).encode()).hexdigest() for group in parts})
        assert (name=='camera_mount' and not any(parts)) or changes[name]>=3,(name,changes)
    series=[entry['process_mib'] for entry in rows]
    last=series[-4:]
    delta=[b-a for a,b in zip(last,last[1:])]
    plateau=all(abs(value)<100 for value in delta) or (max(last)-min(last)<=256 and abs(sum(delta))<200)
    audit=dict(passed=plateau,full_rebuilds=8,memory_mib=series,latest_memory_deltas_mib=delta,
               camera_offset_m=dict(samples=len(offsets),min=min_offsets,max=max_offsets),camera_fov_rad=fovs,
               light_elevation_degrees=elevations,robot_base_quaternion=robot_rotations[0],
               material_rebuild_distinct_hashes=changes,asset_order='matches the predecessor enumeration on 7001')
    write('HOST_DR_MATERIAL_READBACK.json',dict(rebuilds=material_readbacks))
    write('HOST_DR_REBUILD_AUDIT.json',audit)
    assert plateau,('no memory plateau in the last 4 rebuilds',last)
    # Exercise the path that failed after PPO: full auto-resets in a reused
    # scene, rather than only fresh scene rebuilds.
    for i in range(64):
        yield_check()
        COUNTS['reset_attempts']+=1;write('COUNTS.json',COUNTS)
        _,info=env.reset(seed=90270000+i,options={'env_idx':torch.arange(128,device=u.device)})
        task_patch.validate_native_starts(u,info)
        write('REUSED_RESET_PREFLIGHT.json',dict(passed=i==63,completed=i+1,required=64,optimizer_updates=0))
    # Last scene: no course labels are used as autonomous task achievements.
    u._new_curriculum=False
    COUNTS['reset_attempts']+=1;write('COUNTS.json',COUNTS)
    env.reset(seed=90261111,options={'reconfigure':True})
    assert hasattr(u.agent,'finger1_pad') and hasattr(u.agent,'finger2_pad')
    assert not bool(u.get_info()['grasp_bilateral_contact'].any()), 'normal reset starts without a grasp'
    q=[]
    measured_rewards=[]
    measured_capture=[]
    for gripper_action in [1.]*12+[-1.]*12:
        yield_check()
        COUNTS['control_attempts']+=1;write('COUNTS.json',COUNTS)
        action=torch.zeros((128,8),device=u.device);action[:,-1]=gripper_action
        _,reward,_,_,info=env.step(action)
        assert bool(torch.isfinite(reward).all())
        for key in ('grasp_bilateral_contact','grasp_pad_distance'):
            assert info[key].shape==(128,),key
        measured_rewards.append([float(reward.min()),float(reward.max())])
        distances=info['grasp_pad_distance']
        pad=(u.agent.finger1_pad.pose.p+u.agent.finger2_pad.pose.p)*.5
        assert torch.allclose(distances,(u.cube_a.pose.p-pad).norm(dim=-1),atol=1e-6)
        expected=u.compute_dense_reward(obs=None,action=action,info=info)/8
        assert torch.allclose(reward.flatten(),expected,atol=1e-6)
        measured_capture.append(dict(pad_min=float(distances.min()),pad_max=float(distances.max()),
                                     normalized_reward_verified=True))
        q.append(float(u.agent.robot.get_qpos()[:,[7,9]].mean()))
    assert q[11]>.85 and q[-1]<.1,('absolute endpoint readback',q)
    write('NATIVE_PREFLIGHT.json',dict(passed=True,controller=actual,rebuilds=8,rows=rows,
          inherited_dr_sources='old standard Stack runtime frozen copy; new material bound checks only',
          dr_full_new_audit_complete=False,measured_peak_mib=peak,
          endpoints=q,candidate_reward_ranges=measured_rewards,measured_capture=measured_capture,policy_inference=0,optimizer_updates=0,training_steps=0,
          control_transitions=3072,reset_lane_substeps=3072,
          limitation='Still requires full inherited DR/runtime identity review and training-memory smoke.'))
    env.close()

if __name__=='__main__':
    code=0
    try:main()
    except BaseException as e:
        write('NATIVE_FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),
              training_steps=0,optimizer_updates=0,automatic_retry=False,counts=COUNTS))
        traceback.print_exc();code=1
    # Frozen runtime reproduces a driver finalizer crash; preserve its safe exit.
    sys.stdout.flush();sys.stderr.flush();os._exit(code)
