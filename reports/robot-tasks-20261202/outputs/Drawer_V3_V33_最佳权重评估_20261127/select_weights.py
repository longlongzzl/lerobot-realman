from pathlib import Path
import hashlib
import io
import json
import re
import sys
import tarfile
from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
RUNS={'v3':'OpenUpperDrawer_v3_yaw90_gpu0_run2_1',
      'v33':'OpenUpperDrawer_v33_compact_crossbar_scratch_gpu3_retry1_1'}


def select(model):
    rows={}
    for event in LegacyEventFileLoader(str(OUT/'evidence'/(model+'_events'))).Load():
        for value in event.summary.value:
            tag=value.tag
            if tag in ('eval/success_once','eval/success_at_end','eval/return','eval/handle_grasped_once'):
                rows.setdefault(event.step,{})[tag]=value.simple_value
    for step,row in rows.items():
        assert step%40960==0
        row['iteration']=step//40960+1
    best=max(rows,key=lambda step:(rows[step]['eval/success_once'],rows[step].get('eval/handle_grasped_once',0),
                                   rows[step]['eval/return']))
    return dict(run=RUNS[model],rows=rows,selected_step=best,selected_iteration=rows[best]['iteration'])


if __name__=='__main__':
    summary={model:select(model) for model in RUNS}
    cmd="""from pathlib import Path
import hashlib,io,json,sys,tarfile
root=Path('/myhome/lpy/lerobot-sim2real/runs')
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as t:
 for model,choice in choices.items():
  folder=root/choice['run']; matches=list(folder.glob('ckpt_'+str(choice['selected_iteration'])+'_*.pt')); assert len(matches)==1
  weight=matches[0]
  t.add(weight,arcname=model+'.pt')
  meta=dict(source=str(weight),sha256=hashlib.sha256(weight.read_bytes()).hexdigest(),available=sorted(q.name for q in folder.glob('*.pt')))
  payload=json.dumps(meta).encode(); item=tarfile.TarInfo(model+'.json');item.size=len(payload);t.addfile(item,io.BytesIO(payload))
"""
    import subprocess,shlex
    sys.path.insert(0,str(ROOT/'claude_runs_20261023/union8'))
    from remote import HOSTS,BASH
    host=HOSTS['7001']
    args=['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=15','-p',host['port'],'-i',
          'C:/Users/86156/.ssh/'+host['key'],'-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes',
          '-o','UserKnownHostsFile='+(ROOT/host['known']).as_posix(),host['user'],'python3 -B -']
    result=subprocess.run([BASH,'--noprofile','--norc','-c','exec '+shlex.join(args)],
                          input=('choices='+repr(summary)+'\n'+cmd).encode(),capture_output=True,check=True)
    with tarfile.open(fileobj=io.BytesIO(result.stdout),mode='r:gz') as t:
        for model,choice in summary.items():
            meta=json.loads(t.extractfile(model+'.json').read());weight=t.extractfile(model+'.pt').read()
            assert hashlib.sha256(weight).hexdigest()==meta['sha256']
            assert {int(re.match(r'ckpt_(\d+)',n)[1]) for n in meta['available']}=={r['iteration'] for r in choice['rows'].values()}
            choice.update(meta)
            (OUT/model/'policy.pt').write_bytes(weight)
            print(model,choice['selected_step'],choice['selected_iteration'],choice['rows'][choice['selected_step']])
    (OUT/'selection.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
