"""Bind a frozen stochastic-actor fork probe to a milestone and retain actual rewards and values."""
import argparse
import ast
from pathlib import Path

here = Path(__file__).resolve().parent
cli = argparse.ArgumentParser()
cli.add_argument('iteration',type=int,choices=[1640,2050,2441])
it = cli.parse_args().iteration
source = (here/'queue_upper_exploration_1230.py').read_text('utf8')
job = f'diag_tower_stage_sampled_credit_{it:04d}_2222_20261126'

def once(body, old, new):
    if body.count(old)!=1:
        raise ValueError(old[:150])
    return body.replace(old,new)

files = next(n.value for n in ast.parse(source).body if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='files')
old = next(ast.literal_eval(value) for key,value in zip(files.keys,files.values) if key.value=='long_entry.py')
native = once(old, '    frames=[]','    frames=[]\n    trace=[]')
native = once(native, '            after=(first[\'base\']>0) & active',
    """            value=recipient.get_value(input_obs,info['full_private_state']).flatten()
            after=(first['base']>0) & active""")
native = once(native, 'obs,_,term,trunc,info=env.step(action)', 'obs,reward,term,trunc,info=env.step(action)')
native = once(native, '            close=torch.where(valid,torch.minimum(close,d),close)',
    """            trace.append(torch.stack([active,after,reward,value,supported,d,clean,term,trunc,action[:,7]],dim=1).cpu().numpy())
            close=torch.where(valid,torch.minimum(close,d),close)""")
native = once(native, '    rows=[]', """    with torch.no_grad():
        final_value=recipient.get_value({k:obs[k] for k in ('state','rgb_0')},info['full_private_state']).flatten().cpu().numpy()
    trace_file=art/('credit_%s_%d.npz'%(mode,seed))
    np.savez_compressed(trace_file,values=np.stack(trace),final_value=final_value,
                        fields=['active','upper_actor','reward','value','supported','distance','green_grasp','term','trunc','jaw'])
    rows=[]""")
native = once(native, 'return dict(seed=seed,mode=mode,episodes=32,', "return dict(trace=trace_file.name,trace_sha=hashlib.sha256(trace_file.read_bytes()).hexdigest(),seed=seed,mode=mode,episodes=32,")
compile(native,'sampled_credit_capture','exec')
source = once(source,repr(old),repr(native))
source = once(source,"JOB='diag_tower_stage_upper_exploration_1230_2222_20261126_r2'",f"JOB={job!r}")
start = source.index("cp=Path(recipe['checkpoint'])")
stop = source.index("recipe.update(modes=",start)
source = source[:start]+f"""donor=Path(recipe['donor_checkpoint'])
assert sha(donor)==recipe['donor_sha'] and recipe['seeds']==[30003,47281]
official=D/'artifacts/native/evaluation_{it:04d}.json'
ev=json.loads(official.read_bytes())
assert ev['episodes']==256 and ev['iteration']=={it} and ev['training_model_step']=={it}*12288
cp=D/'artifacts/native/milestone_{it:04d}.pt'
recipe.update(iteration={it},checkpoint=str(cp),weights_sha256=sha(cp),model_digest=ev['model_digest'])
"""+source[stop:]
source = once(source,'pins[str(cp)]=sha(cp)',"pins[str(official)]=sha(official)\npins[str(cp)]=sha(cp)")
source = once(source,'Frozen upper policy mean versus three samples from native Normal after identical lower handoff',
              'Frozen upper actor mean and native Normal rollouts with observed rewards and critic values after a matched lower handoff')
compile(source,'queue_sampled_credit','exec')
(here/f'queue_sampled_credit_{it:04d}.py').write_text(source,'utf8')
analysis=(here/'sampled_credit_analysis.py').read_text('utf8')
compile(analysis,'sampled_credit_analysis','exec')
check="""import json
import os
import subprocess
from pathlib import Path
base=Path('/data4/py')
work=base/JOB
art=work/'artifacts'
with (base/'claude_queue/queue.jsonl').open() as stream:
    row=next((r for l in stream if (r:=json.loads(l))['id']==work.name),{})
out=dict(status=row.get('status'),rc=row.get('exit_code'),gpu=row.get('gpu'),finished=(art/'TEARDOWN_READY.json').is_file())
report=art/'REPORT.json'
if report.is_file():
    out['scenes']=len(json.loads(report.read_bytes())['scenes'])
if out['finished'] and row.get('status')=='completed':
    p=subprocess.run(['nice','-n','15','/data4/py/baseline_validation_22/venv/bin/python','-B','-c',ANALYSIS,str(work)],
                     env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),
                     capture_output=True,text=True,timeout=100)
    if p.returncode:raise RuntimeError(p.stderr[-1600:])
    out.update(json.loads(p.stdout))
log=art/'native.log'
if log.is_file():
    with log.open('rb') as stream:
        stream.seek(0,2)
        stream.seek(max(0,stream.tell()-600))
        out['log']=stream.read().decode(errors='replace')
print(json.dumps(out))
""".replace('work=base/JOB','work=base/'+repr(job)).replace(',ANALYSIS,str(work)',','+repr(analysis)+',str(work)')
compile(check,'score_sampled_credit','exec')
(here/f'score_sampled_credit_{it:04d}.py').write_text(check,'utf8')
