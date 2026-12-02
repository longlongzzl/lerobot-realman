from pathlib import Path
import json
import os
import subprocess
p=Path('/data4/py/eval_tower_green_postlift_2441_heldout_2222_20261126/artifacts')
r=json.loads((p/'REPORT.json').read_bytes())
s=r['scenes'][0]
code="import json,numpy as np,sys;data=np.load(sys.argv[1],allow_pickle=False);print(json.dumps(data['fields'].tolist()))"
fields=json.loads(subprocess.check_output(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code,str(p/s['upper_trace'])],text=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='')))
print(json.dumps(dict(ledger='contact_ledger' in s,fields=fields,scene_fields=list(s.keys()))))
