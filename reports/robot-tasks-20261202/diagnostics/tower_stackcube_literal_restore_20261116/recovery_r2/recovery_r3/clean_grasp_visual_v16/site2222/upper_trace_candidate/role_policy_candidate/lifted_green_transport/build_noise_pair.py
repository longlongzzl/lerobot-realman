"""Pair frozen native exploratory rollouts after the policy has already lifted green."""
from pathlib import Path
import ast

here=Path(__file__).resolve().parent
source=(here.parent/'queue_sample_upper_coverage.py').read_text('utf8')
files=next(n.value for n in ast.parse(source).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='files')
native=files.values[0].value
def once(s,a,b):
    assert s.count(a)==1,a[:100]
    return s.replace(a,b)
native=once(native,'def rollout(env,net,seed):','def rollout(env,net,seed,control):')
native=once(native,'    trace=[]', """    trace=[]
    actions=[]
    captures={}
    initial_rgb=[hashlib.sha256(x.tobytes()).hexdigest() for x in obs['rgb_0'].cpu().numpy()]""")
native=once(native,'            obs,paid,term,trunc,info=env.step(action)',"""            have=active&(first[:,4]>0)
            starts=have&(first[:,4]==tick-1)
            for lane in torch.where(starts)[0].tolist():
                captures[lane]=dict(tick=tick,rgb=hashlib.sha256(obs['rgb_0'][lane].cpu().numpy().tobytes()).hexdigest(),
                    state=obs['state'][lane].tolist(),poses=info['full_private_state'][lane,:28].tolist(),
                    mean=mean[lane].tolist(),sampled=action[lane].tolist())
            issued=action.clone()
            if control=='jaw_mean':issued[have,7]=mean[have,7]
            if control=='arm_mean':issued[have,:7]=mean[have,:7]
            axes={'jaw_mean':slice(0,7),'arm_mean':slice(7,8),'sample':slice(0,8)}[control]
            assert torch.equal(action[:,axes],issued[:,axes]) and torch.equal(action[~have],issued[~have])
            actions.append(issued.cpu().numpy().copy())
            obs,paid,term,trunc,info=env.step(issued)""")
native=once(native,"'sample_%d.npz'%seed","'sample_%d_%s.npz'%(seed,control)")
native=once(native,"np.savez_compressed(f,values=np.stack(trace),fields=fields)",
            "np.savez_compressed(f,values=np.stack(trace),fields=fields,issued=np.stack(actions))")
native=once(native,'return dict(seed=seed,action_seed=', 'return dict(seed=seed,control=control,initial_rgb=initial_rgb,captures=captures,action_seed=')
start=native.index('    for seed in spec[\'seeds\']:')
end=native.index('finally:\n    env.close()',start)
native=native[:start]+"""    for seed in spec['seeds']:
        start_rng=rng_state()
        baseline=rollout(env,net,seed,'sample')
        end_rng=rng_state()
        report['scenes'].append(baseline)
        if baseline['captures']:
            for condition in ('jaw_mean','arm_mean'):
                restore(start_rng)
                report['scenes'].append(rollout(env,net,seed,condition))
        restore(end_rng)
        draft=art/'REPORT.pending'
        draft.write_text(json.dumps(report,allow_nan=False))
        draft.replace(art/'REPORT.json')
    assert tensor_digest(net.state_dict())==spec['model_digest']
    assert sum(s['control']=='sample' for s in report['scenes'])==32
"""+native[end:]
compile(native,'pair_noise_after_lift','exec')
a=source.index("files={'long_entry.py'")
b=source.index("(W/'inputs').mkdir",a)
source=source[:a]+"files={'long_entry.py':"+repr(native)+",'site_entry.py':(D/'site_entry.py').read_text()}\n"+source[b:]
source=source.replace('diag_tower_sample_upper_1640_2222_20261126','diag_tower_pair_upper_noise_1640_2222_20261126')
a=source.index("method='")
b=source.index("',seed=411031",a)
source=source[:a]+"method='Native sampling from HOME. At a genuine supported green lift, pair independent changes to jaw or arm sampling using the respective native conditional mean. Frozen parameters, no optimizer."+source[b:]
source=source.replace('evaluation_episodes=1024,max_runtime_seconds=3600','baseline_episodes=1024,evaluation_episodes_max=3072,max_runtime_seconds=10800')
compile(source,'queue_pair_noise','exec')
(here/'queue_pair_noise.py').write_text(source,'utf8')
