"""Run the candidate on native reset/step, with a shadow of the unchanged parent reward."""
from pathlib import Path
import ast

here = Path(__file__).resolve().parent
source = (here.parent/'queue_natural_green_release.py').read_text('utf8')
old = 'diag_tower_natural_green_release_1640_2222_20261126'
new = 'diag_tower_lifted_transport_parity_1640_2222_20261126'
source = source.replace(old, new)
files_node = next(n.value for n in ast.parse(source).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='files' for t in n.targets))
native = files_node.values[0].value
servo = files_node.values[1].value

def once(s, old, new):
    assert s.count(old)==1, old[:100]
    return s.replace(old,new)
native = once(native, 'env=make_env()', """parent_spec=importlib.util.spec_from_file_location('reference_pairs',task/'literal_two_placements.py')
parent_module=importlib.util.module_from_spec(parent_spec)
parent_spec.loader.exec_module(parent_module)
import literal_two_placements as candidate
assert Path(candidate.__file__).resolve()==work/'literal_two_placements.py'
env=make_env()""")
native = once(native, '    records={}\n', """    reference=parent_module.StackCubeTwoPlacements(u)
    streak=torch.zeros_like(times[:,0])
    first_high=torch.zeros_like(streak)
    totals=torch.zeros(6,device=u.device,dtype=torch.long)
    maximum=torch.zeros((),device=u.device)
    records={}
""")
native = once(native, '            sample=torch.cat', """            baseline=reference.reward(obs,action,info)/8
            assert torch.equal(reference.last_pair_rewards['ab'],u._stack_pairs.last_pair_rewards['ab'])
            qualified=u._released_lower.ready&supported&grip&(bottom>.04)
            streak=torch.where(qualified,streak+1,0)
            first_high=torch.where((first_high==0)&(streak>=10),t,first_high)
            mask=(first_high>0)&(t>first_high)&supported&grip&~info['ca_current']
            xy=error[:,:2].norm(dim=1)
            dist=torch.hypot(xy,error[:,2]-.03*(xy>=.02))
            normalized=(8+3+2*(1.-torch.tanh(5.*dist))-(bottom<=.04).float())/8
            expected=torch.where(mask,normalized,baseline)
            maximum=torch.maximum(maximum,(paid-expected).abs().max())
            totals+=torch.stack([active.sum(),(active&mask).sum(),(active&~mask).sum(),
                                 (active&info['ca_current']).sum(),(active&info['good_current']).sum(),
                                 (active&(paid!=baseline)&~mask).sum()])
            sample=torch.cat""")
native = once(native, '    return dict(seed=seed,assist=assist,episodes=32,', """    assert maximum.item()<2e-6 and int(totals[5])==0,(float(maximum),totals.tolist())
    return dict(parity_counts=totals.tolist(),max_abs_error=float(maximum),seed=seed,assist=assist,episodes=32,""")
native = once(native, "for s in report['scenes'])==512", "for s in report['scenes'])==128")
compile(native,'long_entry','exec')
source=once(source, "recipe.update(seeds=src['evaluation_seeds'],conditions=", "recipe.update(seeds=[30001,30008],conditions=")
start = source.index("files={'long_entry.py'")
end = source.index("(W/'inputs').mkdir",start)
files = {'long_entry.py': native,'ik_fast.py':servo}
for name in ('literal_two_placements.py','green_carry_reward.py'):
    files[name]=(here/name).read_text('utf8')
source=source[:start]+'files='+repr(files)+"\nfiles['site_entry.py']=(D/'site_entry.py').read_text()\n"+source[end:]
source=once(source,"recipe.update(seeds=[30001", """assert sha(D/'literal_two_placements.py')=='8ad1dc4e90b13d0f70308f138471ebb2f1f3d6a6efaafbe8e95f328402c19145'
recipe.update(seeds=[30001""")
source=source.replace('evaluation_episodes=512','evaluation_episodes=128')
start=source.index("method='")
end=source.index("',seed=30001",start)
source=source[:start]+"method='Check the live candidate reward against the unmodified parent on every control, including real green lifts and physically guided releases. Frozen policy, no updates."+source[end:]
compile(source,'queue_carry_parity','exec')
(here/'queue_carry_parity.py').write_text(source,'utf8')
