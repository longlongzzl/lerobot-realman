from pathlib import Path
import json,base64,zlib
d=Path(__file__).resolve().parent
W='/home/lpy/claude_exp/ours_tower_six_stage_contact_s1_22_20261130_r1'
Q='/home/lpy/claude_exp_queue_20261027/claude_queue'
J=W.rsplit('/',1)[-1]
NATIVE='/home/lpy/anaconda3/envs/maniskill3/bin/python'
def wrap(c):
    return "import base64,subprocess,sys,zlib\nsys.exit(subprocess.run(["+repr(NATIVE)+",'-B','-'],input=zlib.decompress(base64.b64decode("+repr(base64.b64encode(zlib.compress(c.encode())))+"))).returncode)\n"
src=(d/'read_training.py').read_text('utf8')
p=src[:src.index("with (base/")].replace("base=Path('/data4/py')","base=Path('/home/lpy/claude_exp')").replace("work=base/('codex_tower_'+suffix)","work=Path("+repr(W)+")").replace("job='ours_tower_'+suffix","job="+repr(J))
body=src[src.index("with (base/"):src.index('if events:')].replace("base/'claude_queue/queue.jsonl'","Path("+repr(Q)+")/'queue.jsonl'")
tail="""out.update(site='22',job=job,eval_count=len(events))
if events:
    result=load(events[-1])
    assert result['reward_version']=='tower_six_stage_contact_v1' and result['episodes']==256
    out['latest']=dict(step=result['training_model_step'],it=result['iteration'],episodes=256,now=score(result),
        seed=[s['seed'] for s in result['scenes']],optimizer_updates=result['optimizer_steps'],
        red_toppled_after_stable10=result['placement_counts']['red_toppled_after_stable10'])
for key,f in [('native_log','artifacts/native.log'),('supervisor','artifacts/supervisor.log')]:
    path=work/f
    if path.is_file() and (not health or out['status'] not in ('running','completed')):
        with path.open('rb') as stream:
            stream.seek(0,2);stream.seek(max(0,stream.tell()-1600));out[key]=stream.read().decode(errors='replace')
print(json.dumps(out))
"""
(d/'read22.py').write_text(wrap(p+body+tail),'utf8')
src=(d/'preserve_training.py').read_text('utf8').replace('/data4/py/baseline_validation_22/venv/bin/python',NATIVE).replace("Path('/data4/py')","Path('/home/lpy/claude_exp')").replace("'codex_tower_six_stage_contact_s1_2222_20261129_r3'",repr(J)).replace('diag_tower_six_stage_checkpoints_2222_20261129','diag_tower_six_stage_checkpoints_22_20261130')
(d/'preserve22.py').write_text(wrap(src),'utf8')
src=(d/'verify_training.py').read_text('utf8').replace('/data4/py/codex_tower_six_stage_contact_s1_2222_20261129_r3',W).replace('/data4/py/claude_queue',Q).replace('ours_tower_six_stage_contact_s1_2222_20261129_r3',J)
src=src[:src.index('old=json.loads')]+src[src.index('paths=sorted'):]
src=src.replace(',baseline_final=original','')
(d/'verify22.py').write_text(wrap(src),'utf8')

