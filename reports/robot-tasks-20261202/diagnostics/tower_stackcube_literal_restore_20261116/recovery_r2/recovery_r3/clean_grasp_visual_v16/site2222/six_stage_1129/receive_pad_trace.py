import base64,hashlib,json,sys,time
from pathlib import Path
h=Path(__file__).resolve().parent;sys.path.insert(0,str(h.parent));from zz_run import run
d=Path('D:/codex_project/机器人/tmp/tower_pad_trace_20261201');d.mkdir(exist_ok=True)
while True:
    s=run('zz',h/'get_pad_trace.py')
    assert s['rc']==0,s.get('stderr','')
    r=s['data']
    if r['files']:
        assert len(r['files'])==3
        for k,data in r['files'].items():
            raw=base64.b64decode(data['b64']);assert hashlib.sha256(raw).hexdigest()==data['sha'];(d/k).write_bytes(raw)
        print('received',list(r['files']),flush=True);break
    print(r,flush=True)
    if r['status'] in ('held','failed','blocked'):raise ValueError(r)
    time.sleep(30)
