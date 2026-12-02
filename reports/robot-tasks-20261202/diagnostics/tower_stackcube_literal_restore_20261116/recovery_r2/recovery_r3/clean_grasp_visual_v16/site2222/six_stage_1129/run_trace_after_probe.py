import json,time,sys
from pathlib import Path
h=Path(__file__).resolve().parent;sys.path.insert(0,str(h.parent));from zz_run import run
while True:
    rec=run('zz',h/'queue_pad_trace.py')
    assert rec['rc']==0,rec['stderr']
    if rec['data']['status']!='occupied':
        print(rec['data'],flush=True)
        break
    time.sleep(50)
exec(compile((h/'receive_pad_trace.py').read_bytes(),'receive_pad_trace.py','exec'))
