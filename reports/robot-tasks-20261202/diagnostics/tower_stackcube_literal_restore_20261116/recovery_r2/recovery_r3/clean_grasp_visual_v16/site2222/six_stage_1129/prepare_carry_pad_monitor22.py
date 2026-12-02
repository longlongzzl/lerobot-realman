from pathlib import Path
from inspect_carry_train_pack import unpack
import base64,zlib
h=Path(__file__).resolve().parent
old='ours_tower_six_stage_contact_s1_22_20261130_r1'
new='ours_tower_carry_pad_target_s1_22_20261201_r1'
for op in ('read','preserve','verify'):
    src=unpack(op+'22').replace(old,new).replace('tower_six_stage_contact_v1','tower_six_stage_carry_pad_target_v4').replace('diag_tower_six_stage_checkpoints_22_20261130','diag_tower_carry_pad_target_checkpoints_22_20261201')
    if op=='read':
        key="out.update(site='22',job=job,eval_count=len(events))"
        assert key in src
        src=src.replace(key,key+"\nstats=latest(native/'original_stack_stats.jsonl')\nout['ppo']={k:stats[k] for k in ('iteration','rollout_value_absmax','terminated_count','timeout_only_count','grad_actor','grad_critic','optimizer_steps','approx_kl') if k in stats}")
    compile(src,op,'exec')
    script="import subprocess,sys,base64,zlib\np=subprocess.run(['/home/lpy/anaconda3/envs/maniskill3/bin/python','-B','-'],input=zlib.decompress(base64.b64decode("+repr(base64.b64encode(zlib.compress(src.encode())))+")),stdout=subprocess.PIPE,stderr=subprocess.PIPE)\nprint(p.stdout.decode(),end='')\nprint(p.stderr.decode(),file=sys.stderr,end='')\nraise SystemExit(p.returncode)"
    (h/(op+'_carry_train22.py')).write_text(script,'utf8')
src=(h/'follow22.py').read_text('utf8').replace('Tower_六阶段奖励_20261129\'','Tower_六阶段奖励_20261129/闭爪与搬运同一指腹目标\'').replace("'read22'","'read_carry_train22'").replace("'preserve22'","'preserve_carry_train22'").replace("'verify22'","'verify_carry_train22'")
(h/'watch_carry_train22.py').write_text(src,'utf8')

