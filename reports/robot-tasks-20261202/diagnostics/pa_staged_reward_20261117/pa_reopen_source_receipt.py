from pathlib import Path
import json,collections,statistics
W=Path('/data-training/zz/claude_robot_rl/out/pa_grasp_fresh50m_zz_20261126_r1');A=W/'artifacts'
print('weights', [(p.name,p.stat().st_size) for p in A.iterdir() if p.suffix=='.pt'])
print('best', (A/'BEST.json').read_text())
for fn in ['eval_01563.json','eval_02149.json']:
 d=json.loads((A/fn).read_text())
 groups=collections.defaultdict(list)
 for x in d['lanes']:
  if x['attempts']:
   a=x['attempts'][0];groups[a['failure']].append((x,a))
 print(fn,[(key,len(ls),sum(x['reopened_after_failure'] for x,a in ls),sum(x['reclosed_after_failure'] for x,a in ls),statistics.median([320-a['failure_tick'] for x,a in ls if a['failure_tick'] is not None] or [0])) for key,ls in groups.items()])
print('cache',[(p.name,p.stat().st_size) for p in (W/'runtime/cache').iterdir()])
print('recent',sorted(p.name for p in A.glob('eval*'))[-3:])
