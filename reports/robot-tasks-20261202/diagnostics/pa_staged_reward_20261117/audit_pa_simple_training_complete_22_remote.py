"""Audit the completed simple-grasp training and its three fixed scene evaluations."""
import json,os,subprocess
from pathlib import Path

R=Path('/home/lpy/claude_exp/pa_simple_grasp_102k_22_20261125_r1')
code=r'''
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

R=Path(sys.argv[1])
A=R/'artifacts'
S=R.parent/'pa_home_splitclip_20261101'/'pick_anything_v11_contact_approach_20261018'
sys.path[:0]=[str(S),str(R)]
from grasp_logic import GraspEvents
from pa_grasp_training import classify_rollout
from pa_grasp_attempts import summarize
from pa_simple_grasp_reward import raw_grasp_reward

def read(p):
    return json.loads(Path(p).read_text())
def lines(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
job=next(x for x in lines(q/'queue.jsonl') if x['id']==R.name)
lease=read(job['lease'])
assert (job['status'],job['exit_code'],lease['status'])==('completed',0,'idle')
c=read(R/'CONTRACT.json')
budget=read(R/'BUDGET.json')
entry=read(R/'GLOBAL_COST_BASELINE.json')['all_actual_entry']
res=read(A/'RESULT.json')
assert res['budget']==budget and res['status']=='completed' and res['normal_evaluation_no_prefix'] and res['single_policy_all8']
assert not res['automatic_extension'] and not res['deploy']
assert c['periodic_iterations']==[3046,3052] and c['iterations']==3062 and c['reward_version']=='v12_simple_physical_grasp'
assert c['absolute_reference_monitor_only'] and c['retry_policy_weight']==1
assert not (A/'FAILURE.json').exists()
assert all(sha(p)==h for p,h in read(R/'INPUT_PINS.json').items())
increments={k:budget[k]-entry[k] for k in ('training_completed','physical_completed','evaluation_completed',
    'main_completed','main_attempted','critic_completed','critic_attempted','roi_completed','optimizer_attempted')}
assert (increments['training_completed'],increments['evaluation_completed'],increments['physical_completed'])==(102400,61440,163840)
assert all(budget[k+'_completed']==budget[k+'_attempted'] for k in ['training','physical','evaluation'])
binding=read(A/'SIMPLE_REWARD_BINDING.json')
assert binding['max_reward_error']==0 and binding['training_controls']==102400 and binding['evaluation_controls']==61440
assert sha(R/'resume_parent.pt')==c['resume_checkpoint_sha256']
health=lines(A/'health.jsonl')
assert [x['iteration'] for x in health]==list(range(3043,3063))
maximum_error=0.
training_recovery_count=0
for row in health:
    i=row['iteration']
    assert row['simple_grasp_reward'] and row['absolute_reference_monitor_only'] and row['post_KL']<=.050001
    with np.load(A/'value_diagnostics'/('rollout_%04d.npz'%i)) as z:
        x=torch.from_numpy(z['grasp_reward_inputs'])
        measured=torch.from_numpy(z['grasp_physical'])
        actual=torch.from_numpy(z['rewards'])
    assert x.shape==(320,16,6) and actual.shape==(320,16)
    distance,height,pair,event,table,force=x.unbind(-1)
    reward=raw_grasp_reward(distance,height,dict(grasp_bilateral_contact=pair,
        lift_event=event,touching_table=table,table_contact_force_N=force))/6.
    error=float((reward-actual).abs().max())
    maximum_error=max(maximum_error,error)
    assert error<2e-6
    assert torch.equal(pair,measured[1:,:,0]) and torch.equal(table,measured[1:,:,5])
    assert torch.equal(event.sum(0),measured[-1,:,8]) and bool((event.sum(0)<=1).all())
    training_recovery_count+=read(A/('GRASP_RETRY_TRAIN_%04d.json'%i))['metrics']['stable_lift_after_retry']

old=read(R/'GRASP_RETRY_BASELINE.json')['lanes']
baseline=summarize(old)
assert len(old)==64 and baseline['ever_lift']==22 and baseline['stable_lift_after_retry']==3
hard={(r['seed'],r['lane']) for r in old if r['verified_first_failure']}
assert len(hard)==26

points=[]
for iteration,label,cp_name,new_training in [
        (3046,'periodic_grasp_3046','lift_checkpoint_3046.pt',20480),
        (3052,'periodic_grasp_3052','lift_checkpoint_3052.pt',51200),
        (3062,'grasp_retry_dev64','resume.pt',102400),
    ]:
    result=read(A/('eval_'+label+'.json'))
    retry=read(A/('GRASP_RETRY_EVAL_'+label+'.json'))
    rows=retry['lanes']
    assert len(rows)==64 and result['normal_reset'] and not result['intervention']
    assert result['training_completed']-entry['training_completed']==new_training
    assert result['grasp_retry']==retry['metrics']==summarize(rows)
    assert result['lift']==retry['metrics']['ever_lift']
    assert all((x['seed'],x['lane'],x['model_id'])==(y['seed'],y['lane'],y['model_id']) for x,y in zip(old,rows))
    max_scale_delta=max(float(np.max(np.abs(np.asarray(x['scale'])-np.asarray(y['scale'])))) for x,y in zip(old,rows))
    assert max_scale_delta<1e-6
    for seed in range(300101,300105):
        trace=read(A/('trace_eval_%s_%d.json'%(label,seed)))['trace']
        assert len(trace)==320
        gs=[r for r in rows if r['seed']==seed]
        assert all(t['t']==i+1 for i,t in enumerate(trace))
        p=np.asarray([x['pair'] for x in trace],dtype=bool)
        h=np.asarray([x['object_height'] for x in trace],dtype=np.float32)
        flags=np.asarray([x['lift'] for x in trace],dtype=bool)
        streak=np.zeros(16,dtype=int);ever=np.zeros(16,dtype=bool)
        for t in range(320):
            streak=np.where(p[t]&(h[t]>=np.float32(.04)),streak+1,0)
            ever|=streak>=10
            assert np.array_equal(ever,flags[t]),(label,seed,t)
        for lane,g in enumerate(gs):
            assert g['lane']==lane and trace[-1]['lift'][lane]==g['ever_lift']
            assert trace[-1]['grasp'][lane]==g['ever_grasp'] and trace[-1]['held'][lane]==g['hold_end']
            if g['stable_lift_after_retry']:
                assert len(g['attempts'])>=2 and g['attempts'][0]['failure_tick'] is not None
                assert g['attempts'][0]['release_tick']<g['attempts'][-1]['start_tick']<=g['successful_lift_tick']
        if iteration==3062:
            with np.load(A/('GRASP_EVAL_PHYSICAL_%d.npz'%seed)) as pack:
                f=pack['frames']
            recomputed,_=classify_rollout(torch.from_numpy(f).unbind(0))
            assert all(all(y[k]==v for k,v in x.items()) for x,y in zip(recomputed,gs))
    ckpt=torch.load(A/cp_name,map_location='cpu',weights_only=False)
    assert ckpt['iteration']==iteration and ckpt['reward_version']==c['reward_version']
    assert ckpt['parent']['sha256']==c['resume_checkpoint_sha256']
    assert set(ckpt['rng'])=={'python','numpy','torch','cuda'}
    assert all(bool(torch.isfinite(v).all()) for v in ckpt['model'].values())
    point=dict(iteration=iteration,extra_training=new_training,metrics=retry['metrics'],
        maximum_scale_difference=max_scale_delta,checkpoint_sha=sha(A/cp_name),model_digest=ckpt['model_digest'],
        gained_lift=sum(not x['ever_lift'] and y['ever_lift'] for x,y in zip(old,rows)),
        lost_lift=sum(x['ever_lift'] and not y['ever_lift'] for x,y in zip(old,rows)),
        original_first_failure_26=summarize([x for x in rows if (x['seed'],x['lane']) in hard]),
        raw_jaw_recovery_recomputed=(iteration==3062),lanes=rows)
    points.append(point)
assert res['final']['grasp_retry']==points[-1]['metrics']
assert set(budget.keys()) >= {'main_completed','critic_completed','roi_completed'}
print(json.dumps(dict(passed=True,status=job['status'],exit_code=job['exit_code'],gpu=job['gpu'],
    parent_checkpoint=c['resume_checkpoint_sha256'],stopped_iteration=3062,
    verifier=dict(recomposed_training_controls=102400,max_reward_error=maximum_error,eval_lift_flags_recomputed=61440,
        per_milestone_raw_jaw_inputs='Files with measured jaws are overwritten by the current evaluation; all milestone lane summaries and full pair/height/action traces are archived.'),
    ledger=increments,checkpoint_metrics=points,cp3042_baseline=baseline,
    training_retry_recoveries=training_recovery_count,rounds_with_zero_critic_updates=[h['iteration'] for h in health if h['critic_new_updates']==0],
    main_updates_by_round=[h['new_updates'] for h in health]),allow_nan=False))
'''
p=subprocess.run(['/home/lpy/anaconda3/envs/maniskill3/bin/python','-B','-c',code,str(R)],
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',NO_ALBUMENTATIONS_UPDATE='1',
        PYTHONNOUSERSITE='1',TMPDIR=str(R/'tmp')),
    stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True,timeout=125)
assert p.returncode==0,p.stderr[-5000:]
print(p.stdout.strip())

