from pathlib import Path
import json,time,statistics,subprocess
w=Path('/data-training/zz/claude_robot_rl/out/pa_grasp_fresh50m_zz_20261126_r1')
read=lambda p:json.loads(p.read_bytes())
a=w/'artifacts';h=list(map(json.loads,(a/'health.jsonl').read_bytes().splitlines()));b=read(w/'BUDGET.json');c=read(w/'CONTRACT.json')
def window(s):
 duration=s[-1]['budget']['updated']-s[0]['budget']['updated'];steps=s[-1]['training_completed']-s[0]['training_completed']
 return dict(sps=round(steps/duration,2),seconds=round(statistics.mean(x['seconds'] for x in s),2),elapsed_hours=round(duration/3600,3))
d=dict(controls=b['training_completed'],age=round(time.time()-b['updated']),n=c['num_envs'],horizon=c['num_steps'],rounds=len(h),all=window(h),last50=window(h[-51:]),matched=window(h[:530]),first_hour=window(h[:32]),evaluation=b['evaluation_completed'])
if 'zz'=='7009':
 d['eta_days']=(50000000-b['training_completed'])/(86400*d['all']['sps'])
 d['gpu']=subprocess.getoutput('nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv,noheader')
 d['latest_eval']=read(sorted(a.glob('eval_*.json'))[-1])['stats']
 print(json.dumps(d))
else:print(json.dumps(d))

