import json,sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8",errors="replace")
receipt=json.loads(Path('poll_pa_cp3062_roi_diagnostic_r2_22_remote_22.json').read_text(encoding='utf-8'))
if receipt['rc']:
    print(receipt);sys.exit(1)
run=receipt['data']
print('Status',run['status'],run['budget']['evaluation_completed'])
print(run.get('FAILURE.json',''))
for mode,m in run.get('results',{}).get('modes',{}).items():
    print(mode,m['initial'],m['stats'])
    ls=m['lanes']
    print('lift', [l['tile'] for l in ls if l['ever_lift']], 'no attempt', [l['tile'] for l in ls if not l['attempts']])
    for l in ls:
        if l['tile'] not in [3,5,7,8,9,12,13,15]:
            continue
        f=l['first120']
        print(l['tile'], 'attempt',l['attempts'][0]['start_tick'] if l['attempts'] else None,
              'lift',l['successful_lift_tick'], 'vis',f['visible'], 'confidence',round(f.get('visibility_median',0),3),
              'mean object/center/base/context',[round(f[u]['mean'],3) if u in f else None for u in ('object_cover','center_only_cover','base_cover','context_cover')],
              'base zero/low', [f.get('base_cover',{}).get(u) for u in ('completely_missing','below_10pct')],

              'shift',round(f.get('shift_px_median',0),2),
              'dist_min',round(f.get('min_distance_m',0),3),
              'attention',[round(f.get(k,0),3) for k in ('base_attention_on_object_mean','base_attention_on_rest_of_roi_mean')])
print(run.get('log_tail','').splitlines()[-3:])

