"""Prepare a same-architecture PPO follow-up for a confirmed end-of-run approach failure."""
from pathlib import Path
import shutil
import build_home
import deploy_dock
from build_dock_job import OUT,HERE,TMP

DEST=OUT/'home_reach_training'
WORK='/data4/py/remote_dock_home_reach_20261201_r3'
JOB='pipeline_remote_dock_home_reach_20261201_r3'
PARENT=build_home.WORK

def create():
    shutil.copytree(build_home.DEST,DEST,dirs_exist_ok=True)
    shutil.copyfile(HERE/'home_dense.py',DEST/'home_dense.py')
    shutil.copyfile(HERE/'phase_readback.py',DEST/'phase_readback.py')
    shutil.copyfile(TMP/'home_dense_replay.json',DEST/'home_dense_replay.json')
    p=DEST/'paper_dock_env.py';s=p.read_text()
    s=s.replace("ENV_ID = 'RM75RemoteDockHome-v2'","from home_dense import task_reward\nfrom phase_readback import note\nENV_ID = 'RM75RemoteDockHome-v3'")
    s=s.replace("        return dict(self.progress.step(self.elapsed_steps,x),reach_m=",'''        offset=(pad1+pad2)/2-grip
        x.update(reach_xy=offset[:,:2].norm(dim=-1),reach_z=offset[:,2],span=(pad1-pad2).norm(dim=-1),
                 width_align=(rot[:,:,1]*dock_rot[:,:,1]).sum(-1).abs())
        status=self.progress.step(self.elapsed_steps,x)
        status['stage_reward']=task_reward(x,status)
        note(self,x['reach'],status)
        return dict(status,reach_m=''')
    s=s.replace("info['stage_reward']/4.","info['stage_reward']/17.")
    build_home.put(p,s)
    p=DEST/'paper_entry.py';s=p.read_text()
    s=s.replace("exp_name='remote_dock_home_s2'","exp_name='remote_dock_home_reach_s3'")
    s=s.replace("    args = ppo_rgb.PPOArgs()","    os.environ['DOCK_PHASE_READBACK']='1'\n    args = ppo_rgb.PPOArgs()")
    build_home.put(p,s)
    p=DEST/'run_pipeline.py'
    build_home.put(p,p.read_text().replace('remote_dock_home_s2_*','remote_dock_home_reach_s3_*'))
    deploy_dock.CAP=DEST;deploy_dock.WORK=WORK;deploy_dock.JOB=JOB
    stage=deploy_dock.stage()
    insert="""previous=work.parent/'remote_dock_home_20261201_r2'
rows=map(json.loads,(work.parent/'claude_queue/queue.jsonl').read_text().splitlines())
parent_row=next(r for r in rows if r.get('workdir')==str(previous))
assert parent_row['status']=='completed' and parent_row.get('exit_code')==0
last=json.loads((previous/'TRAIN_HEALTH.jsonl').read_text().splitlines()[-1])
assert last['steps']==1048576 and last['adam_updates_total']>0
result=json.loads((previous/'final_eval/result.json').read_text())
assert result['episodes']==48 and result['counts']['success_at_end']==0
assert json.loads((work/'home_dense_replay.json').read_text())['actual_traces']['home_0']['success']
weights=previous/'runs/remote_dock_home_s2_120129/final_ckpt.pt'
raw=weights.read_bytes()
assert hashlib.sha256(raw).hexdigest()==result['checkpoint_sha256']
summary=dict(parent=str(previous),parent_checkpoint_sha256=result['checkpoint_sha256'],parent_counts=result['counts'],
             training_initialization='same random seed and initial parameters as the original home PPO',
             change='current-distance reach, aligned grasp, transport, release and stability task reward')
receipt=work/'REWARD_CHANGE.json'
receipt.write_text(json.dumps(summary,indent=2))
PINS[receipt.name]=hashlib.sha256(receipt.read_bytes()).hexdigest()
"""
    line="(work/'PINS.json').write_text("
    stage=stage.replace(line,insert+line)
    build_home.put(TMP/'home_reach_stage.py',stage)
    reg=deploy_dock.register().replace("task='RM75RemoteDockPaper-v1'","task='RM75RemoteDockHome-v3'")
    reg=reg.replace('pipeline_remote_dock_paper_20261201_', 'pipeline_remote_dock_home_reach_20261201_')
    reg=reg.replace('training_steps=131072, optimizer_steps=2048','training_steps=1048576, optimizer_steps=16384')
    reg=reg.replace('max_runtime_seconds=7200','max_runtime_seconds=21600').replace('output_ceiling_bytes=536870912','output_ceiling_bytes=2147483648')
    reg=reg.replace('User authorized a new remote-docking paper PPO run after the RM75 simulation passes, on 2222.',
                    'User requested the same paper PPO with only task reward changed. Matched seed, initialization, hyperparameters, camera/DR, and success predicate.')
    build_home.put(TMP/'home_reach_register.py',reg)
    for name in ('home_status.py','home_final_read.py'):
        build_home.put(TMP/('reach_'+name),f'TARGET={WORK!r}\n'+(HERE/name).read_text())

if __name__=='__main__':create()
