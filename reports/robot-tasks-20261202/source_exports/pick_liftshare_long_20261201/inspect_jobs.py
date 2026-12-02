from pathlib import Path
import json,os,subprocess
b=Path('/myhome/lpy/claude_exp_queue_20261027')
q=b/'claude_queue'
rows=[json.loads(l) for l in (q/'queue.jsonl').read_text().splitlines() if l.strip()]
names=['ours_pick_episode_home_step_progress_7009_20261130_r1','ours_pick_home_liftshare_7009_20261201_r1','ours_pick_reflong_full_hold_7009_20261125_r1']
out={}
for j in [j for j in rows if j['id'] in names]:
 r=Path(j['workdir'])
 out[j['id']]={'row':{k:v for k,v in j.items() if k not in ('transfer_manifest','validated_rebuilds','env')},'env':j['env'],'files':[p.name for p in r.iterdir() if p.is_file()],'train':(r/'train.py').read_text(),'ppo':(r/'runtime/lerobot_sim2real/rl/ppo_rgb.py').read_text()}
 if 'reflong_full' in j['id']:
  fixed=[json.loads(l) for l in (r/'fleet_metrics.jsonl').read_text().splitlines() if l.endswith('}') and json.loads(l).get('checkpoint_iteration') is not None]
  out['recovery']=[dict(step=(v['checkpoint_iteration']-1)*40960,failed=v['ever']['verified_failed'],opened=v['ever']['verified_opened'],regrasped=v['ever']['verified_regrasped'],recovered=v['ever']['verified_recovered'],grasp=v['ever']['grasp_ever'],n=v['n']) for v in fixed]
out['scheduler']=(q/'unified_dispatcher.py').read_text()
out['gpus']=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.free','--format=csv,noheader'],universal_newlines=True)
out['active_jobs']=[{k:j.get(k) for k in ('id','status','gpu','priority')} for j in rows if j['status'] in ('running','launching','queued') and 'pick' in j['id']]
print(json.dumps(out))