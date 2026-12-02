"""Build a separate paper job with the canonical home and a fixed docking station."""
import hashlib,json,shutil,sys
from pathlib import Path
import deploy_dock
from build_dock_job import OUT,CAP as PARENT,HERE,TMP

DEST=OUT/'home_training'
WORK='/data4/py/remote_dock_home_20261201_r2'
JOB='pipeline_remote_dock_home_20261201_r2'
ROUNDS=128

def put(path,s):
    compile(s,str(path),'exec')
    path.write_text(s,encoding='utf-8',newline='\n')

def build():
    shutil.copytree(PARENT,DEST,dirs_exist_ok=True)
    for name in ('home_layout.py','home_audit.py'):
        shutil.copyfile(HERE/name,DEST/name)
    p=DEST/'paper_dock_env.py';s=p.read_text()
    s=s.replace("ENV_ID = 'RM75RemoteDockPaper-v1'","from home_layout import DOCK_XY, DOCK_YAW, sample_source\nENV_ID = 'RM75RemoteDockHome-v2'")
    s='\n'.join(v for v in s.split('\n') if not v.startswith('READY_Q = '))
    a=s.index('        # Start open above');b=s.index('        zero=torch.zeros',a)
    s=s[:a]+'''        self.agent.reset(self.rest_qpos.expand(batch,-1).clone())
        scale=self.object_parameters['remote']['scale'][env_idx]
        dock_scale=self.object_parameters['dock']['scale'][env_idx]
        xy,yaw=sample_source(scale,dock_scale)
        quat=torch.zeros((batch,4),device=device)
        quat[:,0],quat[:,3]=torch.cos(yaw/2),torch.sin(yaw/2)
        z=.014*scale+.00035
        self.remote.set_pose(Pose.create_from_pq(p=torch.cat((xy,z[:,None]),dim=-1),q=quat))
        self.dock.set_pose(Pose.create_from_pq(p=[*DOCK_XY,0.],q=euler2quat(0.,0.,DOCK_YAW),device=device))
'''+s[b:]
    put(p,s)
    p=DEST/'paper_entry.py';s=p.read_text().replace('SEED = 120117','SEED = 120129')
    s=s.replace('from camera_contract import CROP_RESIZE','from home_audit import observe_reset,verify_distribution\nfrom camera_contract import CROP_RESIZE')
    s=s.replace('        inspect_controller(base)','        layout=dict(train=observe_reset(base,obs,index,"train"),eval=observe_reset(evaluation.unwrapped,eval_obs,index,"eval"))\n        inspect_controller(base)')
    s=s.replace("records.append({'fov_rad': fov","records.append({'layout': layout, 'fov_rad': fov")
    s=s.replace('    offsets = np.asarray(offsets)','    verify_distribution(records)\n    offsets = np.asarray(offsets)')
    s=s.replace("        for _ in range(3):","        prev_camera=offset.copy()\n        for _ in range(3):")
    s=s.replace('            error = max(error, mismatch)','            assert np.all(np.linalg.norm(positions-prev_camera,axis=1)>1e-7)\n            prev_camera=positions.copy()\n            error = max(error, mismatch)')
    s=s.replace("exp_name='remote_dock_paper_s1'","exp_name='remote_dock_home_s2'")
    s=s.replace("default=16)","default=128)")
    put(p,s)
    p=DEST/'run_pipeline.py'
    put(p,p.read_text().replace('remote_dock_paper_s1_*','remote_dock_home_s2_*'))
    deploy_dock.CAP=DEST;deploy_dock.WORK=WORK;deploy_dock.JOB=JOB
    reg=deploy_dock.register()
    reg=reg.replace("task='RM75RemoteDockPaper-v1'","task='RM75RemoteDockHome-v2'").replace('pipeline_remote_dock_paper_20261201_', 'pipeline_remote_dock_home_20261201_')
    reg=reg.replace('training_steps=131072, optimizer_steps=2048','training_steps=1048576, optimizer_steps=16384')
    reg=reg.replace('max_runtime_seconds=7200','max_runtime_seconds=21600').replace('output_ceiling_bytes=536870912','output_ceiling_bytes=2147483648')
    reg=reg.replace('User authorized a new remote-docking paper PPO run after the RM75 simulation passes, on 2222.',
                    'User requested training from the normal home pose, fixed dock, randomized remote, and validated paper camera and scene DR.')
    put(TMP/'home_register.py',reg);put(TMP/'home_stage.py',deploy_dock.stage())

if __name__=='__main__':build()
