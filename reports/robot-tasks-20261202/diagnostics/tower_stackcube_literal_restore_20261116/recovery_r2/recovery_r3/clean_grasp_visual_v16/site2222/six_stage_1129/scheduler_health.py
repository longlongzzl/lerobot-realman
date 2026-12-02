from pathlib import Path
import subprocess,json,time
q=Path('/data4/py/claude_queue')
recent=sorted(q.iterdir(),key=lambda p:p.stat().st_mtime,reverse=True)
proc=subprocess.check_output(['ps','-eo','etimes,args'],text=True)
print(json.dumps(dict(tick=[(f.name,int(time.time()-f.stat().st_mtime)) for f in recent[:15]],running=[l[:240] for l in proc.splitlines() if 'ops14c_dispatcher.py' in l][:6])))
