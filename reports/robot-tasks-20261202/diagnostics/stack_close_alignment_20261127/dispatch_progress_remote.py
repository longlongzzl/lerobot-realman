import json
from pathlib import Path
import subprocess
import time
pairs=[('/data4/py/claude_queue','eval_stack_close_alignment_2222_20261127_r1'),('/myhome/lpy/claude_exp_queue_20261027/claude_queue','stack_capture_aligned_fresh_7009_20261127_r1')]
for root,ident in pairs:
 q=Path(root)
 if not (q/'unified_dispatcher.py').is_file(): continue
 rows=[json.loads(line) for line in (q/'queue.jsonl').read_text().splitlines() if line.strip()]
 row=next(x for x in rows if x['id']==ident)
 event=q/'events.jsonl'
 with event.open('rb') as f:
  f.seek(max(0,event.stat().st_size-80000))
  lines=f.read().decode(errors='replace').splitlines()
 data=[json.loads(line) for line in lines[1:] if line.startswith('{')]
 status=[(e['event'],e.get('time'),e.get('id'),e.get('reason'),str(e.get('reasons',''))[:1050]) for e in data if e.get('id')==ident or e.get('event') in ('admission_paused','serial_start_paused')]
 src=(q/'unified_dispatcher.py').read_text()
 ps=subprocess.check_output(['ps','-eo','pid,etimes,args'],universal_newlines=True)
 processes=[line.strip()[:330] for line in ps.splitlines() if 'unified_dispatcher.py' in line and ('python' in line or 'dispatcher' in line) and ' ps ' not in line]
 print(json.dumps(dict(time=time.time(),id=ident,state=row['status'],queue_root=row.get('queue_root'),
  events_file_age=time.time()-event.stat().st_mtime,latest_events=status[-6:],
  processes=processes[-8:],cli=[line.strip() for line in src.splitlines()[-125:] if '__main__' in line or 'add_argument' in line or 'dispatch_once' in line])))
