"""Bind a same-start support-box intervention to the verified 25M actor and simulator."""
import ast
from pathlib import Path

here=Path(__file__).resolve().parent
adjust=(here/'correct_support_center.py').read_text('utf8')
def replace(source,a,b):
    assert source.count(a)==1,a
    return source.replace(a,b)
def literal(source,name):
    return next(n.value.value for n in ast.parse(source).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')==name)
def store(name,source):
    compile(source,name,'exec')
    (here/(name+'.py')).write_text(source,'utf8')

probe=(here/'score_held_visual_2050.py').read_text('utf8')
worker=literal(probe,'code')
worker=replace(worker,'rows=[]',adjust+'\n\nrows=[]')
worker=replace(worker,'            raw,vis,raw_center=predict(rgb)',"""            altered,correction=support_center_action(net,dict(state=state,rgb_0=rgb),private,
                torch.ones(len(state),dtype=torch.bool))
            assert (correction[:,0]>.5).all() and correction[:,3].max()<1e-5
            change=(altered-mu).abs().numpy()
            raw,vis,raw_center=predict(rgb)""")
worker=replace(worker,'action_error=float(delta[k])','arm_action_change=float(change[k,:7].max()),jaw_action_change=float(change[k,7]),action_error=float(delta[k])')
worker=replace(worker,"support_comparable=len(support)","median_arm_change=median(support,'arm_action_change'),median_jaw_change=median(support,'jaw_action_change'),support_comparable=len(support)")
start=probe.index('code=')
end=probe.index("p=subprocess.run",start)
store('probe_center_actions_2050',probe[:start]+'code='+repr(worker)+'\n'+probe[end:])

source=(here/'queue_carry_contacts_2050.py').read_text('utf8')
orig=literal(source,'native_code')
native=replace(orig,'def rollout(env,model,seed):',adjust+"""

def rollout(env,model,seed,changed):
    condition='adjusted' if changed else 'native'
    art=work/'artifacts'/condition
    art.mkdir(exist_ok=True)
    recorded_actions=[]
    forks={}""")
action="            action=model.get_action({k:obs[k] for k in ('state','rgb_0')},info['full_private_state'],deterministic=True,alpha=0)"
native=replace(native,action,"""            inputs={k:obs[k] for k in ('state','rgb_0')}
            mu=model.get_action(inputs,info['full_private_state'],deterministic=True,alpha=0)
            stamps=torch.stack([first[k] for k in ('red_grasp3','red_lift10','carried_lower10','carried_green_grasp3','carried_green_lift10')],dim=1)
            qualified=(stamps>0).all(1)&(stamps[:,1:]>=stamps[:,:-1]).all(1)
            selected=active & qualified & (obs['state'][:,22]>.5)
            alt=mu
            audit=mu.new_zeros((len(mu),4))
            if selected.any():
                alt,audit=support_center_action(model,inputs,info['full_private_state'],selected)
                for i in torch.where(selected)[0].tolist():
                    if i not in forks:
                        forks[i]=dict(completed_controls=t,base_action=mu[i].tolist(),new_action=alt[i].tolist(),
                            state=obs['state'][i].tolist(),physics=info['full_private_state'][i].tolist(),
                            rgb=hashlib.sha256(obs['rgb_0'][i].cpu().numpy().tobytes()).hexdigest())
            action=torch.where(selected[:,None],alt,mu) if changed else mu
            recorded_actions.append(torch.cat((action,mu,selected[:,None],audit),dim=1).cpu().numpy().copy())""")
native=replace(native,"    return scene","""    path=art/('actions_%d.npz'%seed)
    np.savez_compressed(path,actions=np.stack(recorded_actions))
    scene.update(forks=forks,condition=condition,action_trace=path.name,action_sha=hashlib.sha256(path.read_bytes()).hexdigest())
    for key in ('clip','release_trace','upper_trace','contact_ledger','action_trace'):
        scene[key]=condition+'/'+scene[key]
    return scene""")
native=replace(native,"        scene=rollout(env,net,seed)\n        report['scenes'].append(scene)","""        state=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
        for changed in (False,True):
            random.setstate(state[0])
            np.random.set_state(state[1])
            torch.set_rng_state(state[2])
            torch.cuda.set_rng_state_all(state[3])
            scene=rollout(env,net,seed,changed)
            report['scenes'].append(scene)""")
compile(native,'paired_support_centers','exec')
source=replace(source,'native_code='+repr(orig),'native_code='+repr(native))
old='eval_tower_green_postlift_2050_fixed_2222_20261126'
job='eval_tower_support_center_2050_2222_20261127'
source=replace(source,old,job)
source=replace(source,"evaluation_episodes=32*len(recipe['seeds'])","evaluation_episodes=2*32*len(recipe['seeds'])")
source=replace(source,'max_runtime_seconds=1800','max_runtime_seconds=3300')
source=replace(source,'output_ceiling_bytes=180000000','output_ceiling_bytes=250000000')
source=replace(source,"method='Deterministic frozen post-lift reward PPO from HOME, '+group+' scenes, ordered lower-to-upper physical scoring with passive contact and payment readback'",
    "method='Matched native and center-corrected learned actions from HOME. After the same ordered green lift, center only the upper visual support box on the original RGB red detection.'")
source=replace(source,"success_metric='original episode-end simultaneous full tower'","success_metric='native full physical tower with condition-specific controls and ordered lower and upper measurements'")
store('queue_center_comparison_2050',source)
check=(here/'check_carry_eval_2050_fixed.py').read_text('utf8').replace(old,job)
store('check_center_comparison_2050',check)
