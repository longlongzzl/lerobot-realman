from pathlib import Path
import ast,base64,zlib
d=Path(__file__).resolve().parent
def scenario(s):
    return (s.replace('/home/lpy/claude_exp_queue_20261027/claude_queue','/myhome/lpy/claude_exp_7001/claude_queue')
             .replace('/home/lpy/claude_exp','/myhome/lpy/claude_exp_7001')
             .replace('ours_tower_six_stage_contact_s1_22_20261130_r1','ours_tower_open_plateau_s1_7001_20261130_r1')
             .replace('diag_tower_six_stage_checkpoints_22_20261130','diag_tower_open_plateau_checkpoints_7001_20261130')
             .replace('/home/lpy/anaconda3/envs/maniskill3/bin/python','/home/lpy/baseline_suite/venv/bin/python')
             .replace('tower_six_stage_contact_v1','tower_six_stage_open_plateau_v2')
             .replace("site='22'","site='7001'"))
for src,dest in [('read22','read_open7001'),('preserve22','preserve_open7001'),('verify22','verify_open7001')]:
    txt=(d/(src+'.py')).read_text('utf8')
    raw=next(x.value for x in ast.walk(ast.parse(txt)) if isinstance(x,ast.Constant) and isinstance(x.value,bytes))
    body=scenario(zlib.decompress(base64.b64decode(raw)).decode())
    compile(body,'read','exec')
    new=scenario(txt.replace(repr(raw),repr(base64.b64encode(zlib.compress(body.encode())))))
    (d/(dest+'.py')).write_text(new,'utf8')
s=(d/'follow22.py').read_text('utf8').replace("run('22',","run('7001',")
s=s.replace("out=Path('D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129')","out=Path('D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129/足够张爪对照')\nout.mkdir(exist_ok=True)")
s=s.replace("state=rpc('read22')","""if not registered:
                check=rpc('queue_open7001')
                if check['result']=='occupied':
                    save(out/'训练进度.json',dict(site='7001',status='waiting_for_empty_training_gpu',priority=90,checked_at=time.time(),steps=0,adam=0))
                    time.sleep(60)
                    continue
                registered=True
            state=rpc('read_open7001')""")
s=s.replace('    last=0','    last=0\n    registered=False').replace("'preserve22'","'preserve_open7001'").replace("'verify22'","'verify_open7001'")
compile(s,'watch','exec');(d/'watch_open7001.py').write_text(s,'utf8')

