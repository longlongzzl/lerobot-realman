from pathlib import Path
import json,statistics
w=Path('/home/lpy/claude_exp/pa_cp2262_pickhome_scratch_20261201_r1');a=w/'artifacts'
read=lambda p:json.loads(p.read_text())
h=[json.loads(x) for x in (a/'health.jsonl').read_text().splitlines() if x.strip()]
def summarize(rows):
 m=[r['training_metrics'] for r in rows]
 return dict(n=sum(x['episodes'] for x in m),grasp=sum(x['ever_grasp'] for x in m),lift=sum(x['ever_lift'] for x in m),home=sum(r['home_end'] for r in rows),carry_frames=sum(r['physical_carry_frames'] for r in rows),actor_updates=sum(r['actor_updates'] for r in rows),critic_updates=sum(r['critic_updates'] for r in rows))
ev=[read(p) for p in sorted(a.glob('eval_*.json'))]
g=read(w/'review_10m/status.json')
print(json.dumps(dict(steps=read(w/'BUDGET.json')['training_completed'],recent20=summarize(h[-20:]),full=summarize(h),eval=[dict(steps=e['training_completed'],attempts=64-e['stats']['no_monitored_attempt'],grasp=e['stats']['ever_grasp'],lift=e['stats']['ever_lift'],home=e['stats']['home_end']) for e in ev],guard_status=g['status'],guard_live=Path('/proc',str(g['pid']),'cmdline').is_file() and 'stop_after_review.py' in Path('/proc',str(g['pid']),'cmdline').read_text(),target=g['steps'])))
