from pathlib import Path
import json,sys
root=Path('/data4/py/claude_queue')
sys.path.insert(0,str(root))
import short_eval_2222 as rules
import inspect
import short_eval_dispatch as dispatch
print(json.dumps(dict(site_validation=inspect.getsource(rules.validate_2222),binding=inspect.getsource(rules.load_bound_spec),checks={n:inspect.getsource(f) for n,f in vars(dispatch).items()
    if inspect.isfunction(f) and f.__module__==dispatch.__name__ and ('valid' in n or 'spec' in n or 'error' in n)},admission=inspect.getsource(rules.admission_errors),constants={k:v for k,v in vars(rules).items()
    if k.isupper() and isinstance(v,(int,str,tuple)) and len(str(v))<1500})))
