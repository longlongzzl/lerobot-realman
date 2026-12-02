import json
import subprocess
import time
from pathlib import Path
q=Path('/data4/py/claude_queue')
exe=Path('/data4/py/baseline_validation_22/venv/bin/python')
ident='eval_stack_close_alignment_2222_20261127_r1'
def row():
    return next(x for l in (q/'queue.jsonl').read_text().splitlines() if l for x in [json.loads(l)] if x['id']==ident)
before=row()
elapsed=time.time()-float((q/'last_gpu_start').read_text())
if before['status']!='queued' or elapsed<310:
    print(json.dumps(dict(status=before['status'],elapsed_since_previous_gpu_start=elapsed)))
else:
    p=subprocess.run([str(exe),'-B',str(q/'ops14c_dispatcher.py'),'--once'],cwd=str(q.parent),
          stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=45,universal_newlines=True)
    after=row()
    print(json.dumps(dict(status=after['status'],gpu=after.get('gpu'),rc=p.returncode,
              stderr=p.stderr[-1300:],elapsed_since_previous_gpu_start=elapsed)))

