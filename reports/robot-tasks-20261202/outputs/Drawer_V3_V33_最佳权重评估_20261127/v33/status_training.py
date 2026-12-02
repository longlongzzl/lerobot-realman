"""Read-only startup health: process identity, frozen code and finite updates."""
import pathlib
import json
import subprocess
import math
import time
import hashlib
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

stage=pathlib.Path('/myhome/lpy/lerobot-sim2real/.codex_stage/drawer_v24_success_event')
launch=json.loads((stage/'formal_launch.json').read_text())
run=pathlib.Path(launch['run']);proc=pathlib.Path('/proc')/str(launch['pid'])
data=dict(pid=launch['pid'],alive=False,run=str(run),gpu=launch['gpu'],log=launch['log'],scalars={},
    nonfinite_scalars=[],fatal_lines=[],timestamp=time.strftime('%Y-%m-%d %H:%M:%S %z'))
if proc.exists():
    fields=(proc/'stat').read_text().split()
    data['alive']=fields[2]!='Z' and fields[21]==launch['process_start_ticks']
    data['process']=subprocess.run(['ps','-p',str(launch['pid']),'-o','pid,etime,pcpu,rss,stat,args'],text=True,capture_output=True).stdout
    data['cmdline']=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
    if data['alive']:
        assert str(pathlib.Path(launch['snapshot'])/'train_drawer_v24.py') in data['cmdline'], 'PID reused'
data['source_hashes_unchanged']=all(hashlib.sha256((pathlib.Path(launch['snapshot'])/name).read_bytes()).hexdigest()==digest for name,digest in launch['source_sha256'].items())
log=pathlib.Path(launch['log']);lines=log.read_text(errors='replace').splitlines()
data['log_bytes']=log.stat().st_size;data['tail']=lines[-14:]
data['fatal_lines']=[line for line in lines if any(key in line for key in
    ('Traceback (most recent','CUDA out of memory','FloatingPointError','no further optimizer updates','no more optimizer updates'))]
data['checkpoints']=[dict(name=path.name,bytes=path.stat().st_size) for path in run.glob('*.pt')]
if list(run.glob('events.out.tfevents.*')):
    accumulator=EventAccumulator(str(run),size_guidance={'scalars':0}).Reload()
    for tag in accumulator.Tags().get('scalars',[]):
        values=accumulator.Scalars(tag)
        if any(not math.isfinite(value.value) for value in values):data['nonfinite_scalars'].append(tag)
        if tag.startswith(('eval/','losses/','train/','charts/learning_rate','time/step')):
            data['scalars'][tag]=dict(step=values[-1].step,value=values[-1].value)
data['gpu_status']=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
data['gpu_processes']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'],text=True)
data['eval_full_horizon']=(data['scalars'].get('eval/episode_len',{}).get('value')==120)
data['posture_terms_zero']=all(data['scalars'].get(key,{}).get('value')==0 for key in ('train/reward_wrist_positive','train/reward_wrist_negative','train/reward_wrist_posture'))
data['first_update_healthy']=(data['alive'] and data['eval_full_horizon'] and data['posture_terms_zero'] and data['source_hashes_unchanged'] and not data['fatal_lines']
    and not data['nonfinite_scalars'] and bool(data['checkpoints'])
    and data['scalars'].get('time/step',{}).get('step',0)>=40960
    and all(key in data['scalars'] for key in ('losses/policy_loss','losses/value_loss','train/reward_v24_final_raw','train/reward_success_event_raw','train/reward_wrist_positive','train/reward_wrist_negative','eval/success_once')))
print(json.dumps({'kind':'text','name':'formal_status.json','data':json.dumps(data,indent=2)}),flush=True)
summary={key:data[key] for key in ('timestamp','pid','alive','gpu','first_update_healthy','eval_full_horizon',
    'source_hashes_unchanged','fatal_lines','nonfinite_scalars','checkpoints')}
summary['tail']=data['tail'][-4:]
summary['gpu_status']=data['gpu_status']
summary['posture_terms_zero']=data['posture_terms_zero']
print('STATUS',json.dumps(summary,ensure_ascii=False),flush=True)
for key in ('time/step','eval/episode_len','eval/success_once','eval/handle_grasped_once',
            'eval/forbidden_contact_once','eval/collision_free_success_once',
            'train/reward_collision_penalty','train/reward_v24_final_raw','train/reward_success_event_raw','train/reward_success_repeat_removed',
            'train/reward_wrist_positive','train/reward_wrist_negative','eval/wrist_outward_grasp_once',
            'losses/policy_loss','losses/value_loss','losses/approx_kl'):
    if key in data['scalars']:
        print(key,json.dumps(data['scalars'][key]),flush=True)
