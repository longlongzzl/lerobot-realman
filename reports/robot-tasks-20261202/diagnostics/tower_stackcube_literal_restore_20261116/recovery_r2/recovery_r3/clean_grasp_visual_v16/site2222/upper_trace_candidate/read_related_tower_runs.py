"""Collect fixed-HOME Tower outputs from the specific prior candidate jobs recorded by the fleet."""
import datetime
import json
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
project=next(p for p in here.parents if (p/'diagnostics/stack_deploy_20261031/remote.py').is_file())
helper=project/'diagnostics/stack_deploy_20261031'
sys.path.insert(0,str(helper))
from remote import run

host=sys.argv[1]
wanted={
    '22': ['ours_tower_camera_boxes_s1_22_20261122'],
    '7001':['ours_tower_stack_release_handoff_s1_7001_20261122'],
    '7009':['ours_tower_carry_gradient_s1_7009_20261122','ours_tower_jaw_history_s1_7009_20261123',
            'ours_tower_camera_jaw_explore_s1_7009_20261123'],
}[host]
index=json.loads((project/'diagnostics/fleet_monitor_20261031/LATEST.json').read_bytes())
snapshot=json.loads(Path(index[host]['path']).read_bytes())['data']
jobs={j['id']:j for q in snapshot['queues'] for j in q.get('inventory',[]) if isinstance(j,dict) and j.get('id') in wanted}
assert set(jobs)==set(wanted) and all(j['status']=='completed' for j in jobs.values())
workdirs={name:jobs[name]['workdir'] for name in wanted}
program="""import json
from pathlib import Path
workdirs=WORKDIRS
runs={}
for name,place in workdirs.items():
    work=Path(place)
    native=work/'artifacts/native'
    hist=[]
    for path in sorted(native.glob('evaluation_*.json')):
        ev=json.loads(path.read_bytes())
        q=ev['physical_quality_counts']
        p=ev['placement_counts']
        scenes=[s['physical_quality'] for s in ev['scenes']]
        assert ev['episodes']==sum(int(s['episodes']) for s in ev['scenes'])
        def joint(key):
            return sum(placed[0] and event[1] for s in scenes for placed,event in zip(s['placement10_flags'],s[key]))
        hist.append(dict(it=ev['iteration'],step=ev['training_model_step'],episodes=ev['episodes'],model=ev['model_digest'],
            lower=p['ab_released_stable10'],upper10=p['both_released_good10'],full=ev['success'],
            green_grip=q['grasp3_counts'][1],green_lift=q['stable_lift4cm10_counts'][1],
            lower_green_grip=joint('grasp3_flags'),lower_green_lift=joint('stable_lift4cm10_flags'),
            milestone=(native/('milestone_%04d.pt'%ev['iteration'])).is_file()))
    health=json.loads((native/'health.jsonl').read_bytes().splitlines()[-1])
    runs[name]=dict(history=hist,steps=health.get('model_step'),adam=health.get('Adam_returned'),native_result=(native/'TRAINING_RESULT.json').is_file())
print(json.dumps(runs))
""".replace('workdirs=WORKDIRS','workdirs='+repr(workdirs))
compile(program,'read_prior_tower','exec')
script=here/('read_related_'+host+'_body.py')
script.write_text(program,'utf8')
now=datetime.datetime.now(datetime.timezone.utc)
recent=0
for line in (helper/'connections.jsonl').read_text('utf8').splitlines()[-2500:]:
    try:
        record=json.loads(line)
        ago=(now-datetime.datetime.fromisoformat(record['time'])).total_seconds()
    except (KeyError,ValueError):
        continue
    recent+=record.get('host')==host and 0<=ago<600
assert recent<16
result=run(host,script)
(here/('read_related_'+host+'.result.json')).write_text(json.dumps(result,ensure_ascii=False),'utf8')
if result['rc']:
    raise RuntimeError(result['stderr'][-700:])
for name,run_data in result['data'].items():
    hist=run_data['history']
    assert hist
    print(json.dumps(dict(job=name,steps=run_data['steps'],adam=run_data['adam'],formals=len(hist),final_lower=hist[-1]['lower'],
       best={k:max(r[k] for r in hist) for k in ('lower','lower_green_grip','lower_green_lift','upper10','full')},
       positives=[(r['it'],r['lower_green_lift'],r['upper10'],r['full']) for r in hist if r['lower_green_lift'] or r['upper10'] or r['full']])))
