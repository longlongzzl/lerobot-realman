"""Run the archived jaw-history policy on its original machine and settings, including all original RNG states."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import sys
import zlib

here=Path(__file__).resolve().parent
research=here.parents[1]/'transport_research_20261122'
project=next(p for p in here.parents if (p/'diagnostics/stack_deploy_20261031').is_dir())
sys.path.insert(0,str(project/'diagnostics/tower_stack_lightonly_20261111/candidate_7001_r5'))
from short_eval_dispatch import validate_row

def replace_once(src,old,new):
    assert src.count(old)==1,old
    return src.replace(old,new)

def encoded(obj):
    return json.dumps(obj,allow_nan=False).encode()

def sha(data):
    return hashlib.sha256(data).hexdigest()

prior=research/'milestone_replays/history_home_links_0003_7009'
old=json.loads((prior/'plan.json').read_bytes())
ev=json.loads((project/'diagnostics/stack_deploy_20261031/inspect_historical_lift_lanes_7009.json').read_bytes())['data']['1230']
assert ev['checkpoint'] and [(v['seed'],v['lane']) for v in ev['lanes']]==[(30004,28)]
job='diag_tower_history_chronology_1230_7009_20261126'
row=json.loads(json.dumps(old['row']).replace(old['row']['id'],job))
spec=dict(old['spec'])
task=spec['task']
cp=task+'/artifacts/native/milestone_1230.pt'
record=task+'/artifacts/native/evaluation_1230.json'
spec.update(site='7009',id=job,iteration=1230,model_step=1230*12288,model_digest=ev['model'],checkpoint=cp,
            weights_sha256=ev['checkpoint_sha'],full_checkpoint_sha256=ev['checkpoint_sha'],seeds=list(range(30001,30005)),
            seed=30001,episodes=128,target_lanes={'30004':[28]},task_version='Tower-ordered-jaw-history-cp1230')
row.update(checkpoint=cp,checkpoint_sha256=spec['weights_sha256'],task_version=spec['task_version'],seed=30001,
           scene_seeds=spec['seeds'],evaluation_episodes=128,method='Frozen original jaw-history checkpoint from HOME on the first four original formal seeds with time-ordered contact, clearance and release recording.')
row['authorization']['max_episodes']=128
source=(prior/'stage_code.py').read_text('utf8')
tree=ast.parse(source)
prev_files=next(n.value for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='files')
files={k:zlib.decompress(base64.b64decode(v)) for k,v in ast.literal_eval(prev_files).items()}
assert all(sha(b)==old['row']['transfer_manifest'][k] for k,b in files.items())
native=(research/'phase_handoff_candidate/record_formal_green.py').read_text('utf8')
a=native.index("    assert digest(root/'policy_state.pt')")
b=native.index('    net.eval()',a)
native=native[:a]+"""    assert digest(Path(spec['checkpoint']))==spec['weights_sha256']
    cp=torch.load(spec['checkpoint'],weights_only=False,map_location='cpu')
    assert cp['model_step']==spec['model_step']
    net.load_state_dict(cp['agent'],strict=True)
"""+native[b:]
a=native.index("    rng=json.loads(")
b=native.index('    with torch.inference_mode():',a)
native=native[:a]+"""    random.setstate(cp['rng_python'])
    np.random.set_state(cp['rng_numpy'])
    torch.set_rng_state(cp['rng_torch'])
    torch.cuda.set_rng_state_all(cp['rng_cuda'])
    del cp
"""+native[b:]
# Keep the original filenames expected by this host's signed common adapter.
files['record_home_holdout.py']=native.encode()
files['recipe.json']=encoded(spec)
files['RUNTIME.json']=encoded(dict(json.loads(files['RUNTIME.json']),episodes=128))
files['PROTOCOL.json']=encoded({key:row[key] for key in json.loads(files['PROTOCOL.json'])})
row['evaluation_protocol_sha256']=sha(files['PROTOCOL.json'])
files['EVALUATION_SPEC.json']=encoded(dict(json.loads(files['EVALUATION_SPEC.json']),native_entry=row['native_entry'],
    native_report=row['artifact_dir']+'/NATIVE_REPORT.json' if 'artifact_dir' in row else row['workdir']+'/artifacts/NATIVE_REPORT.json',
    native_entry_sha256=sha(files['record_home_holdout.py']),evaluation_protocol_sha256=row['evaluation_protocol_sha256']))
row['transfer_manifest']={k:v for k,v in old['row']['transfer_manifest'].items() if k.startswith(task+'/')}
row['transfer_manifest'].update({cp:ev['checkpoint_sha'],record:ev['official_sha']})
row['transfer_manifest'].update({k:sha(v) for k,v in files.items()})
assert not validate_row(row),validate_row(row)
compile(native,'history_order','exec')
probe=next(n.value.args[0].elts[3].value for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='r')
probe=replace_once(probe,"torch.load('policy_state.pt',weights_only=True,map_location='cpu')","torch.load(s['checkpoint'],weights_only=False,map_location='cpu')['agent']")
head=source[:source.index('row=')].replace(old['row']['id'],job)
tail=source[source.index('for k,v in files.items():put'):]
lines=tail.splitlines()
idx=next(i for i,l in enumerate(lines) if l.startswith("r=subprocess.run([row['python']"))
lines[idx]="r=subprocess.run([row['python'],'-B','-c',%r],env=env,cwd=str(w),stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=160)"%probe
stage=head+'row='+repr(row)+'\nfiles='+repr({k:base64.b64encode(zlib.compress(v)).decode() for k,v in files.items()})+'\n'+'\n'.join(lines).replace('episodes=256','episodes=128')+'\n'
queue=(prior/'queue_pair.py').read_text('utf8').replace(old['row']['id'],job)
for name,body in [('stage_history_chronology',stage),('queue_history_chronology',queue)]:
    compile(body,name,'exec')
    (here/(name+'.py')).write_text(body,'utf8')
print(job,spec['episodes'],spec['model_digest'])
