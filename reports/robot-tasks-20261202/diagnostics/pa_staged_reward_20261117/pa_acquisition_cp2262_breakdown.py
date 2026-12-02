from pathlib import Path
import json,itertools,statistics
p=Path('/myhome/lpy/pa_relocated_acquire_first_20261117_r1/mirror/pa_lift_credit_s1_long_7009_20261119_r1/artifacts')
cases=[]
for f in sorted(p.glob('trace_eval_lift_credit_long_dev64_*.json')):
 x=json.loads(f.read_text());t=x['trace']
 for lane in range(x['summary']['episodes']):
  pair=[bool(r['pair'][lane]) for r in t];g=bool(t[-1]['grasp'][lane]);lift=bool(t[-1]['lift'][lane])
  best=max([sum(1 for v in vs) for k,vs in itertools.groupby(pair) if k] or [0])
  cases.append(dict(g=g,l=lift,p=sum(pair),streak=best,h=max([r['object_height'][lane] for r,b in zip(t,pair) if b] or [0]),table=sum(bool(r['table_contact'][lane]) for r in t)))
print(json.dumps(dict(n=len(cases),no_pair=sum(x['p']==0 for x in cases),brief_only=sum(x['p']>0 and not x['g'] for x in cases),grasp=sum(x['g'] for x in cases),lift=sum(x['l'] for x in cases),nonlift_grasps={k:v for k,v in [('n',sum(x['g'] and not x['l'] for x in cases)),('best_streak_median',statistics.median(x['streak'] for x in cases if x['g'] and not x['l'])),('max_height_m_median',statistics.median(x['h'] for x in cases if x['g'] and not x['l'])),('ever_1cm',sum(x['g'] and not x['l'] and x['h']>=.01 for x in cases)),('ever_4cm',sum(x['g'] and not x['l'] and x['h']>=.04 for x in cases))]},nongrasp_touch_table=sum(not x['g'] and x['table']>0 for x in cases))))
