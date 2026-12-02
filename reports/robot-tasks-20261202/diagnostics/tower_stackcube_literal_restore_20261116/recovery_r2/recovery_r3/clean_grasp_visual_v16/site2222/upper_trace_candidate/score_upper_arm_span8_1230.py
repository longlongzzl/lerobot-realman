"""Compare seeded native Normal rollouts only where the physical handoff matches in every branch."""
import json
import statistics
from pathlib import Path

base = Path('/data4/py')
job = 'diag_tower_stage_upper_arm_span8_1230_2222_20261126'
work = base/job
art = work/'artifacts'
previous = base/'eval_tower_stage_matched_upper_1230_2222_20261125/artifacts'
with (base/'claude_queue/queue.jsonl').open() as stream:
    row = next((r for line in stream if (r:=json.loads(line))['id']==job), {})
report_file = art/'REPORT.json'
report = json.loads(report_file.read_bytes()) if report_file.is_file() else {}
finished = (art/'TEARDOWN_READY.json').is_file() and (art/'SIM_RESULT_VERIFIED.json').is_file()
out = dict(status=row.get('status'),gpu=row.get('gpu'),rc=row.get('exit_code'),
           finished=finished,scenes=len(report.get('scenes',[])))
log = art/'native.log'
if not log.is_file():
    log = art/'supervisor.log'
if log.is_file():
    with log.open('rb') as stream:
        stream.seek(0,2)
        stream.seek(max(0,stream.tell()-900))
        out['log']=stream.read().decode(errors='replace')

def nearly(a,b):
    return len(a)==len(b) and all(abs(x-y)<=1e-5 for x,y in zip(a,b))


def same_start(ref,scene,lane):
    a,b=ref['rows'][lane]['handoff'],scene['rows'][lane]['handoff']
    return (a is not None and b is not None and a['t']==b['t'] and a['rgb']==b['rgb'] and
            ref['initial'][lane]==scene['initial'][lane] and nearly(ref['initial_pose'][lane],scene['initial_pose'][lane])
            and nearly(a['physical'],b['physical']))


def brief(rows):
    joined=[r for _,_,r in rows]
    def states(flag):
        return len({(s,i) for s,i,r in rows if r['first'][flag]})
    return dict(attempts=len(rows), **{k:sum(bool(r['first'][k]) for r in joined)
                for k in ('near25','contact','grip3','lift10','full20','lost')},
                task_success=sum(r['success'] for r in joined), base_at_end=sum(r['end_base'] for r in joined),
                distinct_states_near=states('near25'),distinct_states_grip=states('grip3'),distinct_states_lift=states('lift10'),
                median_closest_mm=statistics.median([r['min_mm'] for r in joined if r['min_mm'] is not None]) if any(r['min_mm'] is not None for r in joined) else None)

if finished:
    ref_report=json.loads((previous/'REPORT.json').read_bytes())
    assert ref_report['model']==report['model'] and ref_report['donor_model']==report['donor_model']
    assert report['train_steps']==report['optimizer_updates']==0
    assert len(report['scenes'])==8 and sum(s['episodes'] for s in report['scenes'])==256
    modes=['new_upper','sample_0','sample_1','sample_2']
    groups={(s['seed'],s['mode']):s for s in report['scenes']}
    samples={mode:[] for mode in modes}
    pairs={}
    verified_mean=0
    for ref in ref_report['scenes']:
        if ref['mode']!='new_upper':
            continue
        seed=ref['seed']
        ready=sum(r['handoff'] is not None for r in ref['rows'])
        matched=0
        for i in range(32):
            if not all(same_start(ref,groups[seed,m],i) for m in modes):
                continue
            matched+=1
            for m in modes:
                r=groups[seed,m]['rows'][i]
                samples[m].append((seed,i,r))
            a,b=ref['rows'][i],groups[seed,'new_upper']['rows'][i]
            verified_mean+=all(a[k]==b[k] for k in ('first','end','success','end_base')) and (
                a['min_mm']==b['min_mm'] or (a['min_mm'] is not None and b['min_mm'] is not None and abs(a['min_mm']-b['min_mm'])<.002))
        pairs[str(seed)]=dict(reference_ready=ready,common_matched=matched)
    out.update(pairs=pairs,matched_mean_outcomes=verified_mean,model=report['model'],raw_std=report['action_std'],
               mean=brief(samples['new_upper']),samples=brief(sum([samples[m] for m in modes[1:]],[])),
               per_sample={m:brief(samples[m]) for m in modes[1:]})
    white=json.loads((base/'diag_tower_stage_upper_exploration_1230_2222_20261126_r2/artifacts/REPORT.json').read_bytes())
    assert white['model']==report['model'] and white['action_std']==report['action_std']
    assert report['arm_noise_span']==8 and report['jaw_noise_span']==1
    previous_groups={(s['seed'],s['mode']):s for s in white['scenes']}
    paired_white=[]
    paired_span=[]
    for mode in modes[1:]:
        for seed,i,new_row in samples[mode]:
            ref=previous_groups[seed,mode]
            if same_start(ref,groups[seed,mode],i):
                paired_white.append((seed,i,ref['rows'][i]))
                paired_span.append((seed,i,new_row))
    changes={}
    for flag in ('near25','contact','grip3','lift10','full20','base_at_end'):
        def measured(row):
            return row['end_base'] if flag=='base_at_end' else bool(row['first'][flag])
        pairs=[(measured(a),measured(b)) for (_,_,a),(_,_,b) in zip(paired_white,paired_span)]
        changes[flag]=dict(gains=sum(not a and b for a,b in pairs),losses=sum(a and not b for a,b in pairs))
    out.update(white=brief(paired_white),span8=brief(paired_span),paired_changes=changes,
        median_paired_gain_mm=statistics.median(a['min_mm']-b['min_mm'] for (_,_,a),(_,_,b) in zip(paired_white,paired_span) if a['min_mm'] is not None and b['min_mm'] is not None) if paired_white else None)
print(json.dumps(out))
