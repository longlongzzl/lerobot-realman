import sys,time,json
from pathlib import Path
h=Path(__file__).resolve().parent;sys.path.insert(0,str(h.parent));from zz_run import run
state=None
while True:
    r=run('zz',h/'read_pad_native_ordered.py')
    assert r['rc']==0,r.get('stderr')
    d=r['data'];key=(d['status'],len(d['groups']))
    (h/'read_pad_native_ordered.result.json').write_text(json.dumps(r,indent=2,ensure_ascii=False),'utf8')
    if key!=state:
        print(json.dumps(dict(status=d['status'],groups=d['groups'],tail=d.get('tail','')[-240:]),ensure_ascii=False),flush=True)
    state=key
    if d['status']=='completed' and d['receipt']:break
    if d['status'] in ('failed','held','blocked','cancelled','stopped'):raise RuntimeError(d)
    time.sleep(25)
