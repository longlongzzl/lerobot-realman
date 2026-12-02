"""Bind the frozen 15M PPO distribution to the same physically verified lower placements."""
import ast
import argparse
from pathlib import Path

here = Path(__file__).resolve().parent
site = here.parent
job = 'diag_tower_stage_upper_exploration_1230_2222_20261126_r2'
fixed_job = 'eval_tower_stage_matched_upper_1230_2222_20261125'
cli=argparse.ArgumentParser()
cli.add_argument('--arm-noise-span',type=int,choices=(1,8),default=1)
span=cli.parse_args().arm_noise_span
if span==8:
    job='diag_tower_stage_upper_arm_span8_1230_2222_20261126'

def change(source, before, after):
    if source.count(before) != 1:
        raise ValueError(before[:120])
    return source.replace(before, after)

matched = ast.parse((here/'queue_matched_upper_1230.py').read_text('utf8'))
native = next(ast.literal_eval(n.value) for n in matched.body
              if isinstance(n, ast.Assign) and ast.unparse(n.targets[0])=='native_code')
native = change(native, "    handoff={}", """    handoff={}
    repeat=spec['modes'].index(mode)-1
    action_rng=torch.Generator(device=u.device)
    action_rng.manual_seed(461311 + 100*seed + repeat)
    std=recipient.actor_logstd.detach().exp()
    assert std.numel()==8 and (std>0).all() and float(std[0,7])>=.4-1e-6""")
native = change(native, "            action=torch.where(after[:,None],b,a) if mode=='new_upper' else a", """            if repeat>=0:
                # This is the native independent Normal in get_action. Give it its own
                # generator so hypothetical upper actions cannot change scene randomization.
                b=torch.normal(b,std.expand_as(b),generator=action_rng)
            action=torch.where(after[:,None],b,a)""")
native = change(native, "        for mode in ('old_upper','new_upper'):", "        for mode in spec['modes']:")
native = change(native, "    report=dict(donor_model=", "    report=dict(action_std=net.actor_logstd.detach().exp().flatten().cpu().tolist(),donor_model=")
if span==8:
    native=change(native,"    action_rng=torch.Generator(device=u.device)",
        "    held_delta=torch.zeros(n,7,device=u.device)\n    action_rng=torch.Generator(device=u.device)")
    native=change(native,"                b=torch.normal(b,std.expand_as(b),generator=action_rng)","""                draw=torch.normal(b,std.expand_as(b),generator=action_rng)
                refresh=after & ((idx-first['base'])%8==0)
                held_delta=torch.where(refresh[:,None],draw[:,:7]-b[:,:7],held_delta)
                arm=torch.where(refresh[:,None],draw[:,:7],b[:,:7]+held_delta)
                b=torch.cat((arm,draw[:,7:]),dim=1)""")
    native=change(native,"    report=dict(action_std=","    report=dict(arm_noise_span=8,jaw_noise_span=1,action_std=")
assert native.count("os._exit(0)")==1 and native.index("env.close()") < native.index("torch.cuda.synchronize()") < native.index("os._exit(0)")
compile(native, 'frozen_normal_upper', 'exec')

queue = (site/'queue_frozen_r3_handoff_diag.py').read_text('utf8')
start = queue.index("JOB='")
stop = queue.index("files.update({'recipe.json'", start)
head = f"""JOB={job!r}
W=WORK=Path('/data4/py')/JOB
D=Path('/data4/py/codex_tower_supported_upper_trace_s1_2222_20261125_r1')
src=json.loads((D/'LONG_SPEC.json').read_bytes())
oldrow=json.loads((D/'row.json').read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
previous=Path('/data4/py')/{fixed_job!r}
receipt=json.loads((previous/'artifacts/EVALUATION_RECEIPT.json').read_bytes())
assert receipt['passed'] and receipt['episodes']==128
recipe=json.loads((previous/'recipe.json').read_bytes())
cp=Path(recipe['checkpoint'])
donor=Path(recipe['donor_checkpoint'])
assert recipe['iteration']==1230 and recipe['seeds']==[30003,47281]
assert sha(cp)==recipe['weights_sha256'] and sha(donor)==recipe['donor_sha']
assert recipe['model_digest']=='1a332d6672311374080eff852f21dadd8ee3a5f2292d00b1cf6637f3dfa816eb'
recipe.update(modes=['new_upper','sample_0','sample_1','sample_2'])
spec={{**{{k:src[k] for k in ('queue','dispatcher_sha256','nonce')}},'id':JOB,'checkpoint':str(cp),'checkpoint_sha256':sha(cp)}}
files={{'long_entry.py':{native!r},'site_entry.py':(D/'site_entry.py').read_text()}}
"""
queue = queue[:start]+head+queue[stop:]
queue = change(queue, "str(W)+':'+oldrow['env']['PYTHONPATH']", "str(W)+':'+str(D)+':'+oldrow['env']['PYTHONPATH']")
queue = change(queue, "pins[str(cp)]=sha(cp)", "pins[str(cp)]=sha(cp)\npins[str(donor)]=recipe['donor_sha']\npins[str(previous/'recipe.json')]=sha(previous/'recipe.json')")
queue = change(queue, "task_version='Tower-R3-frozen',method='Matched native and physically guided upper-stage controls',seed=30002",
               "task_version='Tower-qualified-upper-trace',method='Frozen upper policy mean versus three samples from native Normal after identical lower handoff',seed=30003,deterministic=False,training_job=False")
output='queue_upper_exploration_1230.py'
if span==8:
    queue=change(queue,"Frozen upper policy mean versus three samples from native Normal after identical lower handoff",
        "Frozen upper policy with the seven arm noise residuals held for eight controls; jaw resampled each control")
    output='queue_upper_arm_span8_1230.py'
compile(queue, 'queue_frozen_normal_upper', 'exec')
(here/output).write_text(queue,'utf8')
if span==8:
    score=(here/'score_upper_exploration.py').read_text('utf8')
    score=change(score,"job = 'diag_tower_stage_upper_exploration_1230_2222_20261126_r2'",f"job = {job!r}")
    start=score.index("    assert job.endswith('_r2')")
    end=score.index("print(json.dumps(out))",start)
    score=score[:start]+"""    white=json.loads((base/'diag_tower_stage_upper_exploration_1230_2222_20261126_r2/artifacts/REPORT.json').read_bytes())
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
""" +score[end:]
    compile(score,'score_upper_arm_span8','exec')
    (here/'score_upper_arm_span8_1230.py').write_text(score,'utf8')
