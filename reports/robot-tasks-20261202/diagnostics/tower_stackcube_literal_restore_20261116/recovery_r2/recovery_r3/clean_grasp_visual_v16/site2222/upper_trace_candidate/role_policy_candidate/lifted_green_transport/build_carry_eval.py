"""Bind the already-verified HOME replay and video exporter to one new-reward checkpoint."""
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent
iteration=int(sys.argv[1])
group=sys.argv[2]
assert iteration>0 and group in ('fixed','heldout')
subprocess.run([sys.executable,'-B',str(here.parent/'build_reference_eval.py'),str(iteration),group],check=True)
suffix='%04d_%s'%(iteration,group)
def bind(source):
    return (source.replace('codex_tower_released_stack_roles_ref095_s1_2222_20261126_r1','codex_tower_green_postlift_stack_s1_2222_20261126_r1')
        .replace('diag_tower_released_roles_ref095_checkpoints_2222_20261126','diag_tower_green_postlift_checkpoints_2222_20261126')
        .replace('eval_tower_ref_roles_','eval_tower_green_postlift_')
        .replace('Tower-released-StackCube-roles-v1','Tower-released-roles-green-postlift-stack-v1')
        .replace('frozen release-role PPO from HOME','frozen post-lift reward PPO from HOME'))
for action in ('queue','check','export'):
    incoming=here.parent/(action+'_reference_eval_'+suffix+'.py')
    source=bind(incoming.read_text('utf8'))
    if action=='queue':
        marker="assert ev['iteration']==IT and ev['episodes']==256"
        assert source.count(marker)==1
        source=source.replace(marker,marker+" and ev['reward_version']=='tower_green_postlift_stack_v1'")
    if action=='export':
        marker="lane=s['lane']"
        assert source.count(marker)==1 and source.count('dict(media=')==1
        source=source.replace(marker,marker+"\nfirst={key:values[lane] for key,values in s['first_ticks'].items()}")
        source=source.replace('dict(media=','dict(first_ticks=first,media=')
    target=here/(action+'_carry_eval_'+suffix+'.py')
    compile(source,str(target),'exec')
    target.write_text(source,'utf8')
video=(here.parent/'save_reference_eval_movie.py').read_text('utf8')
video=video.replace('export_reference_eval_', 'export_carry_eval_').replace("PPO_20261126')","PPO_20261126/绿块搬运奖励')")
assert '绿块搬运奖励' in video
video=video.replace("reply=json.loads((here/('export_carry_eval_%04d_%s.result.json'%(it,group))).read_bytes())",
    "receipt=sys.argv[3] if len(sys.argv)>3 else 'export_carry_eval_%04d_%s.result.json'%(it,group)\nreply=json.loads((here/receipt).read_bytes())")
(here/'save_carry_eval_movie.py').write_text(video,'utf8')
source=bind((here/'score_held_2050.py').read_text('utf8'))
source=source.replace('eval_tower_green_postlift_2050_fixed_', 'eval_tower_green_postlift_'+suffix+'_')
(here/('score_carry_eval_'+suffix+'.py')).write_text(source,'utf8')
