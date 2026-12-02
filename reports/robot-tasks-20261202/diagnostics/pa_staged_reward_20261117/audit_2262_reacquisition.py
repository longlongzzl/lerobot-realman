from pathlib import Path
import json,itertools
p=Path('/myhome/lpy/pa_relocated_acquire_first_20261117_r1/mirror/pa_lift_credit_s1_long_7009_20261119_r1/artifacts')
cases=[]
for f in sorted(p.glob('trace_eval_lift_credit_long_dev64_*.json')):
 x=json.loads(f.read_bytes()); t=x['trace']
 for lane in range(x['summary']['episodes']):
  flags=[bool(r['pair'][lane]) for r in t]; lift=next((i for i,r in enumerate(t) if r['lift'][lane]),len(t));parts=[];start=0
  for flag,g in itertools.groupby(flags[:lift]):
   steps=len(list(g));parts.append((flag,start,steps));start+=steps
  phase=0;times=[]
  for flag,start,steps in parts:
   if steps>=3 and flag==(phase!=1):
    times.append(start+2);phase+=1
    if phase==3:break
  cases.append(dict(seed=x['summary']['seed'],lane=lane,phase=phase,steps=times,lift=lift<len(t)))
print(json.dumps(dict(episodes=len(cases),lost_before_lift=sum(x['phase']>=2 for x in cases),reestablished=sum(x['phase']==3 for x in cases),later_lift=sum(x['phase']==3 and x['lift'] for x in cases),examples=[x for x in cases if x['phase']==3][:4])))

