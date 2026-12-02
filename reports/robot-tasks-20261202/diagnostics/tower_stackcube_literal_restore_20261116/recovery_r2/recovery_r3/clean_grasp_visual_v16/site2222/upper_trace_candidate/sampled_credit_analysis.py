"""Compare return estimates on paired continuations drawn from the trained actor itself."""
from pathlib import Path
import hashlib
import json
import statistics
import sys
import numpy as np

work=Path(sys.argv[1])
art=work/'artifacts'
base=work.parent
report=json.loads((art/'REPORT.json').read_bytes())
prior=json.loads((base/'eval_tower_stage_matched_upper_1230_2222_20261125/artifacts/REPORT.json').read_bytes())
assert (art/'SIM_RESULT_VERIFIED.json').is_file() and (art/'TEARDOWN_READY.json').is_file()
assert report['train_steps']==report['optimizer_updates']==0 and len(report['scenes'])==8
assert report['donor_model']==prior['donor_model']
groups={(s['seed'],s['mode']):s for s in report['scenes']}

def load_trace(scene):
    path=art/scene['trace']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==scene['trace_sha']
    with np.load(path,allow_pickle=False) as data:
        h=data['values'].astype(float)
        final=data['final_value'].astype(float)
        columns=data['fields'].tolist()
    assert h.shape==(300,32,len(columns)) and final.shape==(32,) and np.isfinite(h).all() and np.isfinite(final).all()
    fields={name:h[:,:,j] for j,name in enumerate(columns)}
    values=np.vstack([fields['value'],final])
    supported=fields['supported'].astype(bool)
    qualified=np.zeros(32,bool)
    run=np.zeros(32,int)
    high=np.zeros_like(supported)
    for step in range(300):
        run=np.where(supported[step],run+1,0)
        qualified|=run>=10
        high[step]=qualified & supported[step]
    return fields,values,np.where(high,.99,.95),np.where(high,1.,.95)

def same_handoff(a,b,i,same_actor):
    x,y=a['rows'][i]['handoff'],b['rows'][i]['handoff']
    if x is None or y is None or x['t']!=y['t'] or x['rgb']!=y['rgb'] or a['initial'][i]!=b['initial'][i]:
        return False
    n=len(x['physical']) if same_actor else len(x['physical'])-8
    return np.allclose(a['initial_pose'][i],b['initial_pose'][i],atol=1e-5,rtol=0) and np.allclose(x['physical'][:n],y['physical'][:n],atol=1e-5,rtol=0)

def score(trace,lane,t):
    data,v,g,lam=trace
    rewards=data['reward'][:,lane]
    values=v[:,lane]
    gamma=g[:,lane]
    decay=gamma*lam[:,lane]
    assert gamma[t-1]>.98 and data['upper_actor'][t,lane] and not data['upper_actor'][t-1,lane]
    def estimate(n):
        weights=np.r_[1.,np.cumprod(decay[t:t+n-1])]
        residual=rewards[t:t+n]+gamma[t:t+n]*values[t+1:t+n+1]-values[t:t+n]
        return float(weights@residual)
    horizons=[min(300-t,96-(phase+t)%96) for phase in range(0,96,12)]
    observed=np.r_[1.,np.cumprod(gamma[t:-1])]@rewards[t:]
    return np.array([estimate(n) for n in horizons]),estimate(300-t),float(observed)

rows=[]
starts={}
modes=['sample_0','sample_1','sample_2']
for seed in sorted({s for s,m in groups}):
    native=groups[seed,'new_upper']
    ref=next(s for s in prior['scenes'] if s['seed']==seed and s['mode']=='new_upper')
    traces={mode:load_trace(groups[seed,mode]) for mode in ['new_upper',*modes]}
    eligible=[i for i in range(32) if same_handoff(ref,native,i,False) and all(same_handoff(native,groups[seed,mode],i,True) for mode in modes)]
    starts[seed]=dict(reference=sum(r['handoff'] is not None for r in ref['rows']),matched=len(eligible))
    for i in eligible:
        r=native['rows'][i]
        t=r['handoff']['t']-1
        for mode in modes:
            lane=groups[seed,mode]['rows'][i]
            tr=traces[mode]
            orig=traces['new_upper']
            prefix=['reward','value','supported','distance','jaw']
            assert all(np.allclose(orig[0][k][:t,i],tr[0][k][:t,i],rtol=1e-5,atol=1e-5) for k in prefix)
            assert abs(orig[1][t,i]-tr[1][t,i])<2e-4
            gain=None if r['min_mm'] is None or lane['min_mm'] is None else r['min_mm']-lane['min_mm']
            row=dict(seed=seed,lane=i,mode=mode,remaining=300-t,gain_mm=gain,
                     mean_base=r['end_base'],sample_base=lane['end_base'],mean_first=r['first'],sample_first=lane['first'],
                     mean_min=r['min_mm'],sample_min=lane['min_mm'],sample_success=lane['success'],mean_success=r['success'])
            start_mm=1000*orig[0]['distance'][t-1,i]
            assert abs(start_mm-1000*tr[0]['distance'][t-1,i])<.01
            row['start_mm']=float(start_mm)
            for who,trace in [('mean',orig),('sample',tr)]:
                data=trace[0]
                valid=data['active'][t:,i].astype(bool) & data['supported'][t:,i].astype(bool)
                distances=data['distance'][t:,i]*1000
                if valid.any():
                    assert abs(float(distances[valid].min())-row[who+'_min'])<.001
                row[who+'_near_ticks']=int(((distances<=25)&valid).sum())
                before=(data['distance'][t-1:-1,i]<=.025)&data['supported'][t-1:-1,i].astype(bool)&data['active'][t:,i].astype(bool)
                jaw=data['jaw'][t:,i][before]
                row[who+'_near_jaw']=dict(n=len(jaw),strong_close=int((jaw>.5).sum()),open=int((jaw<0).sum()),
                                           median=float(np.median(jaw)) if len(jaw) else None)
                scene=native if who=='mean' else groups[seed,mode]
                row[who+'_clip']=scene['clip'] if scene['lane']==i else None
            if t+8<=300 and all(z[0]['supported'][t:t+8,i].all() and z[0]['active'][t:t+8,i].all() for z in (orig,tr)):
                early_sample=float(1000*tr[0]['distance'][t+7,i])
                row['early_own_gain']=float(start_mm-early_sample)
                row['early_vs_mean_gain']=float(1000*orig[0]['distance'][t+7,i]-early_sample)
                row['early_reward_gain']=float((.99**np.arange(8))@(tr[0]['reward'][t:t+8,i]-orig[0]['reward'][t:t+8,i]))
            if r['end']==lane['end']==300:
                a,b=score(orig,i,t),score(tr,i,t)
                row.update(native_adv=(b[0]-a[0]).tolist(),episode_adv=b[1]-a[1],observed=b[2]-a[2])
            rows.append(row)

def stats(rows):
    out=dict(attempts=len(rows),states=len({(r['seed'],r['lane']) for r in rows}))
    if not rows:
        return out
    valid=[r for r in rows if 'native_adv' in r]
    out['full_horizon_pairs']=len(valid)
    for who in ('mean','sample'):
        out[who]={k:sum(bool(r[who+'_first'][k]) for r in rows) for k in ('near25','contact','grip3','lift10','full20','lost')}
        out[who]['base_end']=sum(r[who+'_base'] for r in rows)
        out[who]['official']=sum(r[who+'_success'] for r in rows)
        distances=[r[who+'_min'] for r in rows if r[who+'_min'] is not None]
        out[who]['median_min_mm']=statistics.median(distances) if distances else None
    if valid:
        out['native_prefers_sample']=sum(sum(x>1e-5 for x in r['native_adv'])>4 for r in valid)
        out['episode_prefers_sample']=sum(r['episode_adv']>1e-5 for r in valid)
        out['observed_prefers_sample']=sum(r['observed']>1e-5 for r in valid)
        out['median_delta']={k:statistics.median(statistics.median(r[k]) if k=='native_adv' else r[k] for r in valid) for k in ('native_adv','episode_adv','observed')}
    if rows and all('early_reward_gain' in r for r in rows):
        out['early8_reward_prefers_sample']=sum(r['early_reward_gain']>1e-5 for r in rows)
        out['median_own_early_gain_mm']=statistics.median(r['early_own_gain'] for r in rows)
    return out

improved=[r for r in rows if r['gain_mm'] is not None and r['gain_mm']>=20 and r['mean_base'] and r['sample_base']]
lost=[r for r in rows if r['mean_base'] and not r['sample_base']]
early=[r for r in rows if r.get('early_own_gain',0)>=2 and r.get('early_vs_mean_gain',0)>=2]
near=[{k:r[k] for k in ('seed','lane','mode','start_mm','mean_min','sample_min','mean_near_ticks','sample_near_ticks','mean_near_jaw','sample_near_jaw','mean_clip','sample_clip')} for r in rows if r['mean_first']['near25'] or r['sample_first']['near25']]
print(json.dumps(dict(model=report['model'],starts=starts,all=stats(rows),closer_20mm_with_intact_base=stats(improved),
                      early8_2mm_progress=stats(early),near_cases=near,
                      lost_previously_intact_base=stats(lost),green_grip=stats([r for r in rows if r['sample_first']['grip3']])),allow_nan=False))
