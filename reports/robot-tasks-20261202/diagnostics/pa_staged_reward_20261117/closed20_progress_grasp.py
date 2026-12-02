from pathlib import Path
import json
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue')
j=next(x for x in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if x['id']=='pa_closed20_batched_ledger_7009_20261130_r1')
w=Path(j['workdir']);a=w/'artifacts';read=lambda p:json.loads(p.read_bytes())
b=read(w/'BUDGET.json');h=list(map(json.loads,(a/'health.jsonl').read_bytes().splitlines()));ev=[]
for f in sorted(a.glob('eval_*.json')):
 e=read(f);t=e['stats'];empty=[l for l in e['lanes'] if l['attempts'] and l['attempts'][0]['failure']=='empty_close']
 ev.append(dict(steps=e['training_completed'],attempts=t['episodes']-t['no_monitored_attempt'],grasp=t['ever_grasp'],lift=t['ever_lift'],held=t['hold_end'],retry_lift=t['stable_lift_after_retry'],empty=len(empty),opened=sum(l['reopened_after_failure'] for l in empty),reclosed=sum(l['reclosed_after_failure'] for l in empty),regrasp=sum(l['regrasped_after_failure'] for l in empty)))
sample=h[-20:]
closed={k:sum(x['closed_start_metrics'][k] for x in sample) for k in ['episodes','opened','grasp']}
print(json.dumps(dict(status=j['status'],reason=j.get('reason'),steps=b['training_completed'],gpu=j.get('gpu'),rounds=len(h),recent_closed=closed,updates=sum(x['actor_updates'] for x in sample),recent_rounds=len(sample),evals=ev,fail=read(a/'FAILURE.json') if (a/'FAILURE.json').exists() else None)))

