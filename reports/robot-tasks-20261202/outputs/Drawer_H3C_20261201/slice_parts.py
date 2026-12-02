from pathlib import Path
import sys, json, os, subprocess
from concurrent.futures import ThreadPoolExecutor
from collections import ChainMap
r=Path(__file__).resolve().parent
tmp=Path.cwd()/'tmp/h3c_drawer'
d=Path('D:/Program Files/Bambu Studio')
p=d/'resources/profiles/BBL'
files={f.stem:f for f in p.rglob('*.json')}
def flat(name):
    entry=json.loads(files[name].read_bytes())
    base=flat(entry['inherits']) if entry.get('inherits') else {}
    for i in entry.get('include',[]):base.update(flat(i))
    base.update(entry)
    for k in ['include','inherits']:base.pop(k,None)
    return base
paths=[]
for tag,name in [('machine','Bambu Lab H3C 0.4 nozzle'),('process','0.20mm Standard @BBL H3C'),('filament','Bambu PLA Basic @BBL H3C')]:
    f=tmp/(tag+'.json')
    f.write_text(json.dumps(flat(name)));paths.append(f)
def slicing(model):
    out=tmp/model.stem
    out.mkdir(exist_ok=True)
    cmd=[str(d/'bambu-studio.exe'),'--load-settings',';'.join(map(str,paths[:2])),'--load-filaments',str(paths[2]),'--orient','0','--arrange','1','--slice','0','--outputdir',str(out),'--export-3mf',model.stem+'.3mf',str(model)]
    env=dict(os.environ,TMP=str(tmp),TEMP=str(tmp))
    try:
        z=subprocess.run(cmd,cwd=out,env=env,capture_output=True,timeout=180,creationflags=subprocess.CREATE_NO_WINDOW)
        print(model.name,z.returncode,(z.stdout+z.stderr)[-600:],[(x.name,x.stat().st_size) for x in out.iterdir()],flush=True)
    except Exception as e:print(type(e).__name__,str(e)[:300],flush=True)
if __name__=='__main__':
    models=sorted((r/'print').glob('*.stl'),reverse=True)
    for m in models:slicing(m)

