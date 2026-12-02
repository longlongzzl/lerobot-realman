import sys,inspect,json
sys.path.insert(0,'/data4/py/claude_queue')
import ops14c_dispatcher as d
print(json.dumps(dict(admission=inspect.getsource(d.admission),cards=inspect.getsource(d.loop)[:4700] if hasattr(d,'loop') else ''))) 
