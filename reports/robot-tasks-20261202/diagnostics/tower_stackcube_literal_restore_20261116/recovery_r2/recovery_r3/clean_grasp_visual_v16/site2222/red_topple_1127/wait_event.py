"""Wait for a later formal check, red-topple samples, or a terminal job state."""
import json
from pathlib import Path
import sys
import time
here=Path(__file__).resolve().parent
mode=sys.argv[1]
iteration=int(sys.argv[2]) if len(sys.argv)>2 else 0
while True:
    data=json.loads((here/'watch_carry_training.result.json').read_bytes())['data']
    event=data.get('latest',{})
    counts=data.get('carry_exposure',{}).get('counts',{})
    decision=(mode=='first' and counts.get('red_toppled',0)>0
              or mode=='checkpoint' and event.get('it',0)>=iteration
              or mode=='full' and event.get('now',{}).get('full',0)>0
              or data['status'] not in ('running','starting','queued'))
    if decision:
        keys=('status','steps','adam','latest','red_toppled_after_stable10','carry_exposure')
        print(json.dumps({k:data.get(k) for k in keys}))
        break
    time.sleep(47)

