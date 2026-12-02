from pathlib import Path
import json,statistics
job='eval_tower_sixstage_previous_pick82_2222_20261130_r1'
b=Path('/data4/py')
a=b/job/'artifacts'
row=next(x for x in map(json.loads,(b/'claude_queue/queue.jsonl').read_bytes().splitlines()) if x['id']==job)
report=json.loads((a/'REPORT.json').read_bytes()) if (a/'REPORT.json').exists() else {}
scenes=report.get('scenes',[])
out=dict(status=row['status'],rc=row.get('exit_code'),completed=32*len(scenes))
if scenes:
    checks=[s['first_pick_check'] for s in scenes]
    out['episodes']={k:sum(sum(s['episode_flags'][k]) for s in checks) for k in checks[0]['episode_flags']}
    out['ticks']={k:sum(s['control_counts'][k] for s in checks) for k in checks[0]['control_counts']}
    out['median']={k:statistics.median([v for s in checks for v in s[k]]) for k in ('nearest','nearest_xy','nearest_z','opening_at_nearest')}
    out['tcp_api_difference_m']=max(s['tcp_position_api_error_m'] for s in checks)
    assert report['model']=='59a9fc5caee44362b13954b7f969cb7a3299a8df83f6ac8426d9f98fd8c215d8'
if row['status']=='completed':
    rec=json.loads((a/'EVALUATION_RECEIPT.json').read_bytes())
    assert rec['passed'] and rec['episodes']==128 and rec['training_steps']==rec['optimizer_steps']==0
    match=json.loads((b/'eval_tower_sixstage_first_pick82_2222_20261130_r1/artifacts/REPORT.json').read_bytes())['scenes']
    assert [s['seed'] for s in match]==[s['seed'] for s in scenes]
    out['matched_initial_rgb']=sum(x==y for new,old in zip(match,scenes) for x,y in zip(new['first_rgb_sha256'],old['first_rgb_sha256']))
    out['passed']=True
elif row['status'] in ('held','failed','cancelled','stopped'):
    out['log']=(a/'native.log').read_bytes()[-1900:].decode(errors='replace') if (a/'native.log').exists() else str(row.get('reason'))
print(json.dumps(out))

