"""Rescore already recorded jaw-only forks under the native PPO horizon and full episode."""
from pathlib import Path

here=Path(__file__).resolve().parent
src=(here/'score_close_at_nearest.py').read_text('utf8')
src=src.replace('def longest(mask):',"""def value_trace(folder,scene):
    with np.load(folder/scene['trace'],allow_pickle=False) as data:
        return data['final_value'].astype(float)

def credit(row,final,i,t,stop):
    assert row['active'][t:stop].all() and stop==300
    support=row['supported']>.5
    gamma=np.full(stop,.95)
    carry=np.full(stop,.95*.95)
    run=0
    qualified=False
    for k,flag in enumerate(support):
        run=run+1 if flag else 0
        qualified|=run>=10
        if qualified and flag:
            gamma[k]=carry[k]=.99
    value=np.r_[row['value'],final[i]]
    res=row['reward']+gamma*value[1:]-value[:-1]
    def estimate(n):
        return float(np.r_[1.,np.cumprod(carry[t:t+n-1])] @ res[t:t+n])
    horizons=[min(stop-t,96-(phase+t)%96) for phase in range(0,96,12)]
    return np.array([estimate(n) for n in horizons]),estimate(stop-t),horizons

def longest(mask):""")
src=src.replace("        starts.add((s['seed'],i))","""        starts.add((s['seed'],i))
        assert abs(n['value'][t]-o['value'][t])<2e-4 and rb['end']==ra['end']==300
        old96,old300,horizons=credit(o,value_trace(old,ref),i,t,ra['end'])
        new96,new300,_=credit(n,value_trace(art,s),i,t,rb['end'])
        native_jaw=e['unmodified_jaw'][t:end]
        success_ticks=np.flatnonzero(clean[t:end])
        first_clean=int(success_ticks[0]+1) if len(success_ticks) else None""")
src=src.replace('            immediate_reward_delta=',"""            first_clean_offset=first_clean,native_jaw_if_free=np.round(native_jaw,3).tolist(),
            actual_closed_jaw_rad=np.round(e['actual_jaw_rad'][t:end],3).tolist(),
            replay_horizons=horizons,native_adv_delta=np.round(new96-old96,4).tolist(),
            whole_episode_adv_delta=round(new300-old300,4),immediate_reward_delta=""")
compile(src,'score_jaw_credit','exec')
(here/'score_jaw_credit.py').write_text(src,'utf8')
