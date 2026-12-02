from pathlib import Path
import json,subprocess,sys,time
root=Path(__file__).resolve().parent
with (root/'STARTED.json').open('x') as f:json.dump({'time':time.time()},f)
for name,args in [('learn.py',[]),('natural.py',['absolute']),('natural.py',['current_delta'])]:
    subprocess.run([sys.executable,'-B','-u',str(root/'safe_entry.py'),str(root/name),*args],cwd=root,check=True)
(root/'COMPLETED.json').write_text(json.dumps({'finished':time.time()}))

