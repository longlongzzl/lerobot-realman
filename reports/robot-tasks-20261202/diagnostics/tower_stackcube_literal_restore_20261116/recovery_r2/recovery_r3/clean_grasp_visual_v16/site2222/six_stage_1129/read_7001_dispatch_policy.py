import inspect
import json
import sys
from pathlib import Path
q = Path('/myhome/lpy/claude_exp_7001/claude_queue')
sys.path.insert(0,str(q))
import unified_dispatcher as d
print(json.dumps(dict(cycle=inspect.getsource(d.tick), storage=d.storage_ok(), host=d.C['host'])))
