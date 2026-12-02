from pathlib import Path
import json
p=Path('/myhome/lpy/pa_relocated_acquire_first_20261117_r1/mirror/pa_lift_credit_s1_long_7009_20261119_r1/artifacts/trace_eval_lift_credit_long_dev64_300101.json')
x=json.loads(p.read_bytes())
def brief(x):
 if isinstance(x,dict):return list(x)[:80]
 if isinstance(x,list):return (len(x),brief(x[0])) if x else []
 return x
print(brief(x));print({k:brief(v) for k,v in x.items()} if isinstance(x,dict) else brief(x[0]))

