"""Compare the 20M learners on a shared real lift from the original 20M HOME policy."""
import ast
from pathlib import Path
here=Path(__file__).resolve().parent
def constant(s,name):
    return next(n.value for n in ast.parse(s).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')==name)
def change(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
q=(here/'queue_carry_eval_1640_fixed.py').read_text('utf8')
pair_queue=(here/'queue_paired_learned_1640.py').read_text('utf8')
src=constant(pair_queue,'files').values[0].value
src=change(src,'return dict(seed=seed,label=label,episodes=32,',
    "values=np.stack(traces)\n    done=int(((first[:,5]>0).cpu().numpy()&((values[:,:,fields.index('active')]>.5)&(values[:,:,fields.index('success')]>.5)).any(0)).sum())\n    return dict(seed=seed,label=label,episodes=32,success=done,")
compile(src,'pair_native_20M','exec')
q=change(q,'native_code='+repr(constant(q,'native_code').value),'native_code='+repr(src))
# The terminal report uses the actual successes of all entered evaluation episodes.
q=change(q,"episodes=sum(s['episodes'] for s in report['scenes']),","episodes=sum(s['episodes'] for s in rep['scenes']),")
q=change(q,"successes=sum(s['success'] for s in report['scenes']),","successes=sum(s['success'] for s in rep['scenes']),")
q=change(q,"job='eval_tower_green_postlift_1640_fixed_2222_20261126'","job='eval_tower_equal_step_1640_2222_20261127'")
q=change(q,"evaluation_episodes=32*len(recipe['seeds'])","evaluation_episodes=2*32*len(recipe['seeds'])")
q=change(q,'max_runtime_seconds=1800','max_runtime_seconds=3300')
q=change(q,"method='Deterministic frozen post-lift reward PPO from HOME, '+group+' scenes, ordered lower-to-upper physical scoring'",
    "method='Equal 20M-step frozen policies from the same real green lifts. The old policy controls all prior actions from HOME; after lift, compare old and new native arm and jaw.'")
q=change(q,"success_metric='original episode-end simultaneous full tower'","success_metric='full released supported tower for 20 controls after matched real lift under a common learned prefix'")
marker='observer=None'
sources="""
old=BASE/'codex_tower_released_stack_roles_ref095_s1_2222_20261126_r1'
reference=BASE/'eval_tower_ref_roles_1640_fixed_2222_20261126'
rr=json.loads((reference/'artifacts/EVALUATION_RECEIPT.json').read_bytes())
rb=json.loads((reference/'recipe.json').read_bytes())
assert rr['passed'] and rr['training_steps']==rr['optimizer_steps']==0 and rr['episodes']==256
old_cp=Path(rb['checkpoint'])
original_eval=old/'artifacts/native/evaluation_1640.json'
oe=json.loads(original_eval.read_bytes())
assert oe['iteration']==IT==1640 and oe['reward_version']=='tower_phase_handoff_v1' and oe['model_digest']==rb['model_digest']
assert oe['training_model_step']==ev['training_model_step']==20152320 and sha(old_cp)==rb['weights_sha256']
old_model=dict(path=str(old_cp),sha256=sha(old_cp),model=oe['model_digest'],step=20152320)
new_model=dict(path=str(cp),sha256=sha(cp),model=ev['model_digest'],step=20152320)
recipe.update(learners=dict(donor=old_model,old=old_model,new=new_model),conditions=['old','new'])
additional=[old_cp,original_eval,reference/'recipe.json',reference/'artifacts/EVALUATION_RECEIPT.json']
for name in ('TRAIN_CONFIG.json','TRAIN_ENV.json','model_runtime.py','actor_release_roles.py','actor_target_roles.py','full_task_factory.py','inputs/tower4_env.py'):
    assert (old/name).read_bytes()==(D/name).read_bytes(),name
    additional.extend([old/name,D/name])
"""
q=change(q,marker,sources+'\n'+marker)
q=change(q,"source_files=[D/","source_files=additional+[D/")
compile(q,'queue_equal_step_1640','exec')
(here/'queue_equal_step_1640.py').write_text(q,'utf8')
score=(here/'score_paired_learned_0820.py').read_text('utf8')
score=change(score,'iteration=820','iteration=1640')
score=change(score,'eval_tower_paired_learned_carry_%04d_2222_20261126','eval_tower_equal_step_%04d_2222_20261127')
marker='pairs=[];miss=0;proposed=0'
check="""
old_fixed=Path('/data4/py/eval_tower_ref_roles_1640_fixed_2222_20261126/artifacts')
original=json.loads((old_fixed/'REPORT.json').read_bytes())
assert original['model']==rep['models']['old']['model']==rep['models']['donor']['model']
old_matches=[]
"""
score=change(score,marker,check+'\n'+marker)
marker="    da,aa=read(a);db,ab=read(b)"
check="""
    original_seed=next(s for s in original['scenes'] if s['seed']==seed)
    assert a['initial_rgb']==original_seed['first_rgb_sha256']
    p=old_fixed/original_seed['upper_trace'];assert hashlib.sha256(p.read_bytes()).hexdigest()==original_seed['upper_trace_sha']
    with np.load(p,allow_pickle=False) as z:
        expected=dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
    equal=[]
    for i,n in enumerate(original_seed['original_episode_end_steps']):
        same=all(np.allclose(da[k][:n,i],expected[other][:n,i],rtol=1e-5,atol=3e-5) for k,other in
                 [('lower','supported'),('held','grip'),('xy','xy'),('z','z'),('top_pose','top_pose'),('top_load','top_load')])
        equal.append(bool(same))
    old_matches.extend(equal)
"""
score=change(score,marker,marker+'\n'+check)
score=change(score,'episodes=512,successes_read_from_traces','episodes=512,old_full_trajectory_matches=sum(old_matches),successes_read_from_traces')
score=change(score,'return dict(first_hold=until-j,',"""reason='end' if until==len(held) or not active[until] else ('lower_support' if not lower[until] else 'green_grip')
    return dict(first_break=reason,jaw_at_switch=float(h['jaw'][j+1,i]) if j+1<len(held) else None,
        previous_jaw=float(h['jaw'][j,i]),first_hold=until-j,""")
compile(score,'score_equal_step_1640','exec')
compile(constant(score,'code').value,'score_equal_step_trace','exec')
(here/'score_equal_step_1640.py').write_text(score,'utf8')

reverse=change(q,"job='eval_tower_equal_step_1640_2222_20261127'","job='eval_tower_equal_step_new_start_1640_2222_20261127'")
reverse=change(reverse,'learners=dict(donor=old_model,old=old_model,new=new_model)','learners=dict(donor=new_model,old=old_model,new=new_model)')
reverse=change(reverse,'The old policy controls all prior actions from HOME','The new policy controls all prior actions from HOME')
reverse=change(reverse,"additional=[old_cp,original_eval,reference/'recipe.json',reference/'artifacts/EVALUATION_RECEIPT.json']", """new_ref=BASE/'eval_tower_green_postlift_1640_fixed_2222_20261126'
new_receipt=json.loads((new_ref/'artifacts/EVALUATION_RECEIPT.json').read_bytes())
assert new_receipt['passed'] and new_receipt['episodes']==256 and new_receipt['optimizer_steps']==0
additional=[old_cp,original_eval,reference/'recipe.json',reference/'artifacts/EVALUATION_RECEIPT.json',new_ref/'recipe.json',new_ref/'artifacts/EVALUATION_RECEIPT.json']""")
compile(reverse,'queue_reverse_20M','exec')
(here/'queue_equal_step_new_start_1640.py').write_text(reverse,'utf8')
reverse_score=change(score,'eval_tower_equal_step_%04d_2222_20261127','eval_tower_equal_step_new_start_%04d_2222_20261127')
reverse_score=change(reverse_score,'/eval_tower_ref_roles_1640_fixed_','/eval_tower_green_postlift_1640_fixed_')
reverse_score=change(reverse_score,"original['model']==rep['models']['old']['model']","original['model']==rep['models']['new']['model']")
reverse_score=change(reverse_score,"assert a['initial_rgb']==original_seed","assert b['initial_rgb']==original_seed")
reverse_score=change(reverse_score,'np.allclose(da[k][:n,i],expected','np.allclose(db[k][:n,i],expected')
reverse_score=change(reverse_score,'old_full_trajectory_matches=','new_full_trajectory_matches=')
compile(reverse_score,'score_reverse_20M','exec')
compile(constant(reverse_score,'code').value,'score_reverse_20M_traces','exec')
(here/'score_equal_step_new_start_1640.py').write_text(reverse_score,'utf8')
