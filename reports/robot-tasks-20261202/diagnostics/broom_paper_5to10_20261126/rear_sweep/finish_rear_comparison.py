"""Write the paired report when both native simulations finish."""
import json
import os
from pathlib import Path
import sys
import time

from compare_rear_sweep import NAMES, compare

def save(path, value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2))
    os.replace(temp,path)

if __name__=='__main__':
    group=Path(sys.argv[1])
    output=Path(__file__).resolve().parent
    roots=[group/v for v in NAMES.values()]
    deadline=time.monotonic()+8*86400
    while time.monotonic()<deadline:
        if all((r/'MISS_RECOVERY_RESULT.json').is_file() and (r/'COMPLETED.json').is_file() for r in roots):
            try:
                result=compare(group)
            except json.JSONDecodeError:
                time.sleep(1)
                continue
            save(output/'PAIRED_EVAL.json',result)
            break
        for r in roots:
            guard=r/'TRAINING_GUARD.json'
            if guard.is_file():
                try:
                    state=json.loads(guard.read_text())
                except json.JSONDecodeError:
                    continue
                if state['exit_code']!=0 or state['reason']:
                    raise RuntimeError(f'{r.name}: {state}')
        time.sleep(45)
    else:
        raise TimeoutError('Paired evaluation did not finish within the two native job time limits')
