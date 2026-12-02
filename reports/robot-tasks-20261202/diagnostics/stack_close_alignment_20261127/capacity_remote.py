import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
q=next((p for p in map(Path,['/home/lpy/claude_exp_queue_20261027/claude_queue','/myhome/lpy/claude_exp_queue_20261027/claude_queue','/data4/py/claude_queue','/data-training/zz/claude_robot_rl/claude_queue']) if (p/'unified_dispatcher.py').is_file()),None)
suites=[p for p in map(Path,['/home/lpy/baseline_validation_22','/myhome/lpy/baseline_suite','/home/lpy/baseline_suite','/data4/py/baseline_validation_22']) if (p/'venv/bin/python').is_file()]
suites=[dict(path=str(p),files={f:(p/f).exists() for f in ['vendor/mani_skill','resources/maniskill_data','resources/test2017','resources/wood_texture_650','resources/greenscreen.png']}) for p in suites]
gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],universal_newlines=True)
candidates=[]
if q:
 spec=importlib.util.spec_from_file_location('queue_inspection',q/'unified_dispatcher.py')
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 for line in gpus.splitlines():
  i,uid,total,free,util=[v.strip() for v in line.split(',')]
  i,total,free=map(int,[i,total,free])
  item=dict(gpu=i,total=total,free=free,util=int(util))
  for tag,peak in [('train',14556),('audit',6500)]:
   job=dict(id='stack_align_capacity_probe',priority=30,priority_tier_requested=2,preferred_gpu=i,allowed_gpus=[i],measured_peak_mib=peak,validated_rebuilds=0,evaluation_peak_covered=False)
   try: item[tag]=m.admission(job,i,uid,total,free,m.active_leases(i,uid))[0]
   except Exception as e: item[tag]=str(e)
  candidates.append(item)
prior=q/'eval_stack_fresh_gripper_22_20261125_r1.result.json' if q else None
print(json.dumps(dict(queue=str(q) if q else None,suites=suites,mem=m.mem() if q else None,
 storage=m.storage_ok() if q else None,cards=candidates,prior_audit=json.loads(prior.read_text()) if prior and prior.is_file() else None,
 active_other='not read')))

