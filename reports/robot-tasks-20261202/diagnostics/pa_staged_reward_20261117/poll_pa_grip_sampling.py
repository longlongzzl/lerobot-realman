from pathlib import Path
import json
B=Path('/data-training/zz/claude_robot_rl/out');W=B/'pa_retry_grip_sampling_20261128_r1';A=W/'artifacts';Q=B/'dispatcher_ops16'
read=lambda p:json.loads(p.read_text())
j=next(x for x in map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()) if x['id']==W.name)
d=dict(status=j['status'],exit=j.get('exit_code'),gpu=j.get('gpu'),eval=read(W/'BUDGET.json')['evaluation_completed'],reason=j.get('reason'))
for f in ['FAILURE.json','RESULT.json']:
 if (A/f).is_file():d[f]=read(A/f)
cases={}
for mode in ['mean','sample']:
 f=A/('eval_'+mode+'.json')
 if f.is_file():
  e=read(f);l=e['lanes'];empty=[x for x in l if x['attempts'] and x['attempts'][0]['failure']=='empty_close']
  d[mode]=dict(stats=e['stats'],empty=len(empty),after_empty_open=sum(x['reopened_after_failure'] for x in empty),after_empty_reclose=sum(x['reclosed_after_failure'] for x in empty),after_empty_regrasp=sum(x['regrasped_after_failure'] for x in empty))
  cases[mode]={(x['seed'],x['tile'],x['model_id']):x for x in l}
if len(cases)==2:
 old=read(B/'pa_retry_paired_20261127_r1/repair/artifacts/eval_00004.json')
 d['mean_matches_prior']=all(cases['mean'][(l['seed'],l['tile'],l['model_id'])]==l for l in old['lanes'] if l['seed'] in (300101,300104))
 assert set(cases['mean'])==set(cases['sample'])
 shared=[k for k in cases['mean'] if all(cases[m][k]['attempts'] and cases[m][k]['attempts'][0]['failure']=='empty_close' for m in cases)]
 d['matched_empty']=dict(n=len(shared),open={m:sum(cases[m][k]['reopened_after_failure'] for k in shared) for m in cases})
print(json.dumps(d))
