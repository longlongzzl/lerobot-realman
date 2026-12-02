import json
from pathlib import Path
import sys,time
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from zz_run import run
while True:
    answer=run('zz',here/'check_smoke.py')
    (here/'check_smoke.result.json').write_text(json.dumps(answer,ensure_ascii=False,indent=2),'utf8')
    if answer['rc']:raise RuntimeError(answer.get('stderr',''))
    state=answer['data']
    if state['status'] not in ('queued','running','starting'):
        print(json.dumps(state),flush=True)
        break
    time.sleep(50)

