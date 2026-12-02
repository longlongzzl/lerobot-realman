from pathlib import Path
import json,os,hashlib
h=Path(__file__).resolve().parent
p=Path('D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129/奖励验证.json')
doc=json.loads(p.read_bytes())
ready=json.loads((h/'stage22.result.json').read_bytes())['data']
actual=json.loads((h/'read22.result.json').read_bytes())['data']
init=ready['initial']
assert actual['job']==ready['id'] and actual['guard']['uuid'] and actual['init']['fresh_file_sha256']==init['sha256']
assert ready['six_stage']['passed'] and actual['native_reward']['max_error']==0 and actual['native_reward']['passed']
assert actual['init']['model_step']==actual['init']['optimizer_steps']==actual['init']['optimizer_states']==0 and actual['init']['parent_checkpoint'] is None
doc['native_training_start']=dict(job=ready['id'],server='22',gpu=actual['gpu'],initial=init,
    assets=ready['assets'],six_stage_cpu=ready['six_stage'],guard=actual['guard'],native_reward=actual['native_reward'],home=actual['home'])
q=p.with_suffix('.pending');q.write_text(json.dumps(doc,ensure_ascii=False,indent=2),'utf8');os.replace(q,p)

