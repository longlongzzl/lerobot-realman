from pathlib import Path
import base64,hashlib,json,os,tempfile,zlib
from datetime import datetime,timezone,timedelta
h=Path(__file__).resolve().parent
root=Path('D:/codex_project/机器人')
out=root/'outputs/Tower_三木块_红块碰倒惩罚_20261127'
receipt=json.loads((h/'select_1127_baseline.result.json').read_bytes())
assert receipt['rc']==0
r=receipt['data']
meta=json.loads((h/'baseline_actor_for22.result.json').read_bytes())['data']
sha=lambda b:hashlib.sha256(b).hexdigest()
weights=zlib.decompress(base64.b64decode(meta['blob']))
test=r['verification']
assert sha(weights)==meta['file_sha'] and meta['original_sha']==r['checkpoint_sha256'] and meta['model']==test['model'] and meta['step']==test['step'] and test['actions_match']
def atomic(p,b):
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        name=f.name
        f.write(b)
    os.replace(name,p)
local=out/'Tower_1127_CP2441_policy.pt'
if local.exists():assert sha(local.read_bytes())==meta['file_sha']
else:atomic(local,weights)
m=root/'CURRENT_TOWER.json'
sel=dict(selected_on=datetime.now(timezone(timedelta(hours=8))).isoformat(),task='Tower',version='2026-11-27 red topple',site=r['site'],workdir=r['current_directory'],resolved_workdir=r['selected_directory'],checkpoint=r['checkpoint'],checkpoint_sha256=r['checkpoint_sha256'],model_digest=test['model'],step=test['step'],local_inference_weights=str(local),local_inference_weights_sha256=meta['file_sha'],reward=r['reward'],reward_source=r['reward_file'],reward_source_sha256=r['reward_sha256'],entry=r['native_entry'],ppo=r['ppo'],trainer_sha256=r['trainer_sha256'],verification=str(h/'select_1127_baseline.result.json'),evaluation=str(h.parent/'red_topple_1127/verify_carry_finished.result.json'))
if m.exists():assert json.loads(m.read_bytes()).get('model_digest')==test['model']
atomic(m,(json.dumps(sel,ensure_ascii=False,indent=2)+'\n').encode())
ag=root/'AGENTS.md'
hint='## 2026-12-01 Tower 当前工作版本'
if hint.encode() not in ag.read_bytes():
    with ag.open('ab') as f:
        f.write(('\n\n'+hint+'\n\n用户已选回 11 月 27 日的红块碰倒惩罚版。Tower 后续评估和修改以项目根目录 CURRENT_TOWER.json 中的源码、原版 PPO 和 CP2441 权重为起点。2222 当前入口为 /data4/py/codex_tower_current。\n').encode())
seen=json.loads(m.read_bytes())
assert sha(Path(seen['local_inference_weights']).read_bytes())==seen['local_inference_weights_sha256'] and Path(seen['verification']).is_file()
print(json.dumps(dict(selected=seen['version'],weight_bytes=len(weights),digest=seen['model_digest'])))
