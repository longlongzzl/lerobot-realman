"""Prepare paired natural HOME evaluations for the final model."""
import ast
from pathlib import Path

here=Path(__file__).resolve().parent
base=here.parent/'upper_trace_candidate/role_policy_candidate/lifted_green_transport'
old_run='green_postlift_stack_s1_2222_20261126_r1'
new_run='green_postlift_red_topple_s1_2222_20261127_r1'


def write(name, source):
    compile(source, name, 'exec')
    (here/name).write_text(source, 'utf8')


def once(text, old, new):
    assert text.count(old)==1, old
    return text.replace(old,new)


def substitute(text, group):
    return (text.replace(old_run,new_run).replace('tower_green_postlift_stack_v1','tower_green_postlift_red_topple_v1')
            .replace('diag_tower_green_postlift_checkpoints_2222_20261126','diag_tower_red_topple_checkpoints_2222_20261127')
            .replace('Tower-released-roles-green-postlift-stack-v1','Tower-released-roles-green-postlift-red-topple-v1')
            .replace('eval_tower_green_postlift_2441_fixed_2222_20261126','eval_tower_red_topple_2441_'+group+'_2222_20261127'))


for group in ('fixed','heldout'):
    queue=substitute((base/'queue_carry_contacts_2441.py').read_text('utf8'),group)
    queue=once(queue,"group='fixed'","group="+repr(group))
    native=next(n.value.value for n in ast.parse(queue).body if isinstance(n,ast.Assign)
                and getattr(n.targets[0],'id',None)=='native_code')
    new=once(native,"payments['ca']-2*rt.float()", "payments['ca']-2*rt.float()-2*payments['red_toppled'].float()")
    new=once(new,"up_blue,upper_role_before,info['phase_current']]", "up_blue,upper_role_before,info['phase_current'],payments['red_toppled']]")
    new=once(new,"'upper_role_before','lower_phase_after']", "'upper_role_before','lower_phase_after','red_toppled_paid']")
    compile(new,'native_eval','exec')
    queue=once(queue,'native_code='+repr(native),'native_code='+repr(new))
    queue=once(queue,'if empty and dispatcher.storage_ok() and shutil.disk_usage(W).free>400000000:\n            assert dispatcher.admission(dict(row),1,uuid,int(total),int(free),[])[0]','if (empty and dispatcher.storage_ok() and shutil.disk_usage(W).free>400000000\n                and dispatcher.admission(dict(row),1,uuid,int(total),int(free),[])[0]):')
    write('queue_eval_'+group+'.py',queue)
    for op in ('check','export'):
        source=(base/(op+'_carry_eval_2441_fixed.py')).read_text('utf8')
        write(op+'_eval_'+group+'.py',substitute(source,group))
    audit=substitute((here/'audit_baseline.py').read_text('utf8'),group)
    audit=once(audit, "paid=tilt & observed", "paid=tilt & observed\n        assert np.array_equal(paid,col['red_toppled_paid'][:end,lane]>.5)")
    audit=once(audit,"assert total['episodes']==256 and total['ordered_lowers']==181 and total['toppled_ordered']==19", "assert total['episodes']==256 and 0<=total['toppled_ordered']<=total['ordered_lowers']<=total['recorded_lowers']")
    write('score_eval_'+group+'.py',audit)

source=(base/'save_carry_eval_movie.py').read_text('utf8')
source=once(source,'Tower_三木块_PPO_20261126/绿块搬运奖励','Tower_三木块_红块碰倒惩罚_20261127')
write('save_movie.py',source)

