"""Measure how frequently the late collision seen in the video recurs in native HOME episodes."""
import json,os,subprocess
from pathlib import Path
b=Path('/data4/py')
w=b/'eval_tower_green_postlift_1230_fixed_2222_20261126'
q=next(r for x in (b/'claude_queue/queue.jsonl').read_bytes().splitlines() if (r:=json.loads(x))['id']==w.name)
out=dict(status=q['status'],gpu=q.get('gpu'),rc=q.get('exit_code'),reason=q.get('reason'))
art=w/'artifacts'
code="""
import numpy as np,json,sys,hashlib
from pathlib import Path
a=Path(sys.argv[1]);r=json.loads((a/'REPORT.json').read_bytes())
receipt=json.loads((a/'EVALUATION_RECEIPT.json').read_bytes())
assert receipt['passed'] and receipt['episodes']==256 and receipt['training_steps']==receipt['optimizer_steps']==0
rows=[];changes=[];lower_cases=[]
def read(s,k,suffix):
    f=a/s[k];assert hashlib.sha256(f.read_bytes()).hexdigest()==s[k+suffix]
    with np.load(f,allow_pickle=False) as z:return dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
for s in r['scenes']:
    f=s['first_ticks']
    h=read(s,'upper_trace','_sha')
    p=read(s,'contact_ledger','_sha')
    for dim,zshift in [('x',0.),('y',0.),('z',.035)]:
        assert np.max(np.abs(p['goal_'+dim]-p['red_'+dim]-zshift))<2e-6
    for i in range(32):
        times=[f[n][i] for n in ('red_grasp3','red_lift10','carried_lower10','carried_green_grasp3','carried_green_lift10')]
        if all(times[:3]) and times[:3]==sorted(times[:3]):
            begin=times[2]-1;end=s['original_episode_end_steps'][i]
            ax,ay=p['red_x'][begin:end,i],p['red_y'][begin:end,i]
            bx,by=p['blue_x'][begin:end,i],p['blue_y'][begin:end,i]
            red_move=1000*np.hypot(ax-ax[0],ay-ay[0])
            blue_move=1000*np.hypot(bx-bx[0],by-by[0])
            restored=(h['supported'][begin:end,i]>.5)&(p['lower_reward'][begin:end,i]==8)
            entry=dict(seed=s['seed'],lane=i,red_over20=bool((red_move>20).any()),
                red_over20_and_full_lower_reward=bool(((red_move>20)&restored).any()),
                both_over20_and_full_lower_reward=bool(((red_move>20)&(blue_move>20)&restored).any()),
                max_shift_mm=float(red_move.max()))
            if 'upper_role_before' in p:
                upper=p['upper_role_before'][begin:end,i]>.5
                inactive=p['lower_phase_after'][begin:end,i]<.5
                assert np.all(p['upper_reward'][begin:end,i][inactive]==0)
                entry.update(upper_off_steps=int((upper&inactive).sum()),
                    topple=bool((p['red_up_z'][begin:end,i]<np.cos(np.pi/6)).any()))
            lower_cases.append(entry)
        if not all(times) or times!=sorted(times): continue
        begin=times[-1]-1;end=s['original_episode_end_steps'][i]
        v={k:z[begin:end,i] for k,z in h.items()};g={k:z[begin:end,i] for k,z in p.items()}
        held=(v['active']>.5)&(v['grip']>.5);support=v['supported']>.5
        assert held[0] and support[0]
        redmm=1000*np.hypot(g['red_x']-g['red_x'][0],g['red_y']-g['red_y'][0])
        side=held&(v['base_pose']>.5)&(g['green_red_N']>.05)&(v['xy']>.02)&(v['z']<0)
        breaks=np.flatnonzero(~(held&support))
        stop=int(breaks[0]) if len(breaks) else len(held)
        during=(np.arange(len(held))<stop)
        avel=g['red_spin']
        is_side=bool(side.any())
        coll_idx=int(np.flatnonzero(side)[0]) if is_side else None
        clean=held&support&(v['xy']>.020)&(v['z']<0)&(v['top_pose']<.5)&(v['clearance']>.040)
        section=(np.arange(len(held))>0)&clean
        paid_gain=np.diff(g['upper_reward'])
        dx=-1000*np.diff(v['xy']);dz=1000*np.diff(v['z'])
        for j in np.flatnonzero(section[:-1]&section[1:]):
            changes.append((s['seed'],i,float(dx[j]),float(dz[j]),float(paid_gain[j])))
        rows.append(dict(seed=s['seed'],lane=i,lift=times[-1],first_hold=stop,side_contact=is_side,
            early_break_side=bool(stop<len(held) and not support[stop] and side[max(0,stop-3):stop+4].any()),
            below50=bool(np.any(during&(v['xy']<=.050))),final_or_above=bool(np.any(during&(v['xy']>=.02)&(v['z']>=0))),
            best_xy_mm=float(1000*v['xy'][during].min()),max_red_shift_while_held_mm=float(redmm[held].max()),
            max_red_shift_mm=float(redmm.max()),requalified_after_20mm=bool(np.any((redmm>20)&support&(g['lower_reward']==8))),
            first_side_xy_mm=None if coll_idx is None else float(1000*v['xy'][coll_idx]),
            first_side_z_mm=None if coll_idx is None else float(1000*v['z'][coll_idx]),
            peak_red_spin_after_grasp=float(avel.max()),full=bool(f['carried_full20'][i] and s['success_flags'][i])))
counts={k:sum(x[k] for x in rows) for k in ['side_contact','early_break_side','below50','final_or_above','requalified_after_20mm','full']}
anchored=dict(ordered_lower=len(lower_cases),**{k:sum(x[k] for x in lower_cases) for k in
    ['red_over20','red_over20_and_full_lower_reward','both_over20_and_full_lower_reward']})
if lower_cases and 'upper_off_steps' in lower_cases[0]:
    anchored.update(upper_target_upper_reward_off_controls=sum(x['upper_off_steps'] for x in lower_cases),
        red_tilt_over_30=sum(x['topple'] for x in lower_cases))
inwards=[x for x in changes if x[2]>.1]
down_paid=[x for x in inwards if x[3]<-.1 and x[4]>1e-5]
tradeoff=dict(eligible_consecutive_controls=len(changes),moved_inwards_over_01mm=len(inwards),
              moved_inwards_and_down_over_01mm=sum(x[3]<-.1 for x in inwards),inwards_and_down_with_higher_carry_pay=len(down_paid),
              represented_episodes=len({x[:2] for x in down_paid}))
print(json.dumps(dict(episodes=receipt['episodes'],ordered_lifts=len(rows),counts=counts,low_flight_transitions=tradeoff,lower_anchor=anchored,
    median_best_xy_mm=float(np.median([x['best_xy_mm'] for x in rows])) if rows else None,rows=rows)))
"""
if (art/'REPORT.json').exists():out['completed_seeds']=len(json.loads((art/'REPORT.json').read_bytes())['scenes'])
if out['status']=='completed':
    proc=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code,str(art)],capture_output=True,text=True,
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},timeout=60)
    if proc.returncode:raise RuntimeError(proc.stderr[-1400:])
    out.update(json.loads(proc.stdout))
elif out['status'] in ('failed','cancelled','stopped'):
    log=art/'native.log'
    if log.is_file():
        with log.open('rb') as f:f.seek(0,2);f.seek(max(0,f.tell()-2000));out['tail']=f.read().decode(errors='replace')
print(json.dumps(out))
