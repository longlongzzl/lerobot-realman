import json,statistics
from pathlib import Path
j=json.loads(Path('poll_pa_retry_paired_zz.json').read_text(encoding='utf-8'))['data']
print(j['status'],j['gpu'],j.get('log',''))
for arm,s in j['arms'].items():
 print(arm,s['controls'],s['eval'],s.get('SOURCE.json'),s.get('FAILURE.json'),s['health'])
 for e in s['evals']:
  examples=e['empty_commands']
  print(e['iteration'],[(k,e['stats'][k]) for k in ('ever_grasp','ever_lift','no_monitored_attempt','reopened_after_failure','reclosed_after_failure','regrasped_after_failure','stable_lift_after_retry')], e['stats']['first_failure_by_reason'])
  if examples: print('empty probe averages',len(examples),{k:round(statistics.median(x[k] for x in examples),4) for k in ('target_fraction','min_command_fraction','max_jaw_reopening','std')})

