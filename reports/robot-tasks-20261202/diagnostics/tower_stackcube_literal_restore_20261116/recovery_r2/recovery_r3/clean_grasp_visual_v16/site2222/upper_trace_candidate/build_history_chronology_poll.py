import json
from pathlib import Path

here=Path(__file__).resolve().parent
research=here.parents[1]/'transport_research_20261122'
original=(research/'phase_handoff_candidate/score_formal_green_order.py').read_text('utf8')
body=original[original.index('tests='):original.index("out=d/'formal_order_checked.json'")]
extra="""target=next(r for r in scored if r['formal_target'])
scene=next(v for v in report['scenes'] if v['seed']==target['seed'])
i=target['lane']
with np.load(d/scene['trace'],allow_pickle=False) as z:
    h=z['trace'][:,i]; cols=z['fields'].tolist()
    get=lambda name:h[:,cols.index(name)]
    active=get('active')>.5
    red=active&(get('red_grip')>.5)&(get('table_touch')<.5)
    green=active&(get('green_grip')>.5)&(get('table_touch')<.5)
    red_lift=red&(get('red_bottom')>.04)
    delta=np.stack([get('tcp_'+axis)-get('green_'+axis) for axis in 'xyz'],axis=-1)
    target['red_lift_intervals']=intervals(red_lift,10)
    target['green_lift_intervals_any_time']=intervals(green&(get('green_bottom')>.04),10)
    target['closest_green_mm']=float(1000*np.linalg.norm(delta,axis=1).min())
    target['grasp_approaches']=[]
    for first,last in target['green_clean_intervals']:
        before=max(0,first-14);stop=first-1
        target['grasp_approaches'].append(dict(first=first,last=last,
            tcp_minus_green_mm=np.round(1000*delta[stop],2).tolist(),
            preceding_commands=np.round(get('jaw_action')[before:stop+1],3).tolist(),
            actual_jaw_rad=np.round(get('jaw_measured')[before:stop+1],3).tolist() if 'jaw_measured' in cols else [],
            peak_mm=float(1000*get('green_bottom')[stop:last].max())))
print(json.dumps(dict(summary=sums,scenes=scenes)))
"""
head="""import hashlib,json,sys
from pathlib import Path
import numpy as np
d=Path(sys.argv[1]);work=d.parent
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
spec=read(work/'recipe.json')
formal=read(Path(spec['task'])/'artifacts/native/evaluation_1230.json')
report=read(d/'REPORT.json')
assert read(d/'NATIVE_REPORT.json')['passed'] and formal['model_digest']==report['model']==spec['model_digest']
assert report['training_steps']==report['optimizer_steps']==0 and len(report['scenes'])==4
"""
code=head+body+extra
compile(code,'score_history_order','exec')
queue=(here/'queue_history_chronology.py').read_text('utf8')
tail="""from pathlib import Path
import json,subprocess,os
art=w/'artifacts'
with (q/'queue.jsonl').open() as stream:
    row=next((v for v in map(json.loads,stream) if v['id']==job),{})
out=dict(job=job,status=row.get('status','occupied'),rc=row.get('exit_code'),gpu=row.get('gpu'))
if (art/'REPORT.json').is_file():
    out['recorded']=len(json.loads((art/'REPORT.json').read_bytes())['scenes'])
if out['status']=='completed':
    assert out['rc']==0
    p=subprocess.run([r['python'],'-B','-c',SCORE,str(art)],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1'),
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True,timeout=90)
    if p.returncode:raise RuntimeError(p.stderr[-1500:])
    out.update(json.loads(p.stdout))
if out['status'] in ('failed','cancelled'):
    log=art/'native.log'
    if log.is_file():
        with log.open('rb') as stream:
            stream.seek(0,2);stream.seek(max(0,stream.tell()-2200));out['log']=stream.read().decode(errors='replace')
print(json.dumps(out))
"""
before=queue[:queue.index("print(json.dumps(dict(result=status")]
body=before+tail.replace('SCORE,str(art)',repr(code)+',str(art)')
compile(body,'poll_history','exec')
(here/'poll_history_chronology.py').write_text(body,'utf8')
