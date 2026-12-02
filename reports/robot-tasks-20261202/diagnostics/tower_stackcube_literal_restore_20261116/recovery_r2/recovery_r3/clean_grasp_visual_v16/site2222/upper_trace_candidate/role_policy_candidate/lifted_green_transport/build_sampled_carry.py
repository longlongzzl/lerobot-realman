"""Sample one preserved learner from independent HOME seeds and retain causal movies of near placements."""
import ast
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
it=int(sys.argv[1])
assert it>0
source=(here.parent/'queue_sample_upper_coverage.py').read_text('utf8')
files=next(n.value for n in ast.parse(source).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='files')
native=files.values[0].value
def once(s,a,b):
    assert s.count(a)==1,a[:120]
    return s.replace(a,b)
native=once(native,'    trace=[]','    trace=[]\n    frames=[]\n    issued=[]')
native=once(native,"'mean_jaw','latch_before']","'mean_jaw','latch_before','jaw_clear']")
native=once(native,"gg=u.agent.is_grasping(c)&~table",
    "gg=u.agent.is_grasping(c)&~table\n            jaw_clear=~u._compute_contact_mask(u.gripper_links,c)")
native=once(native,'mean[:,7],latch],1)','mean[:,7],latch,jaw_clear],1)')
native=once(native,"            inputs={k:obs[k]", """            if (tick-1)%4==0:
                frames.append(obs['rgb_0'].cpu().numpy().copy())
            inputs={k:obs[k]""")
native=once(native,'            obs,paid,term,trunc,info=env.step(action)',
    '            issued.append(action.cpu().numpy().copy())\n            obs,paid,term,trunc,info=env.step(action)')
native=once(native,"    np.savez_compressed(f,values=np.stack(trace),fields=fields)","""    values=np.stack(trace)
    np.savez_compressed(f,values=values,fields=fields,issued=np.stack(issued))
    data=dict(zip(fields,np.moveaxis(values,-1,0)))
    stamps=first.cpu().numpy()
    ticks=np.arange(1,301)[:,None]
    order=(stamps[:,:5]>0).all(-1)&(np.diff(stamps[:,:5],axis=1)>=0).all(-1)
    after=(data['active']>.5)&(data['lower']>.5)&order[None,:]&(ticks>=stamps[None,:,4])
    actual=after&(data['top_pose']>.5)&(data['top_load']>.5)&(data['jaw_clear']>.5)
    held=after&(data['green_grip']>.5)
    pose=(held&(data['top_pose']>.5)).any(0)
    near=(held&(data['xy']<=.020)).any(0)
    good=(after&(data['success']>.5)&(stamps[:,5]>0)[None,:]).any(0)
    clip=None
    if near.any() or actual.any() or good.any():
        lane=max(range(32),key=lambda i:(bool(good[i]),bool(actual[:,i].any()),bool(pose[i]),bool(near[i]),-i))
        n=int(remaining[lane])
        movie=art/('sampled_%d_lane%02d.mp4'%(seed,lane))
        imageio.mimwrite(str(movie),[frame[lane] for frame in frames[:(n+3)//4]],fps=max(1,round(u.control_freq/4)),codec='libx264',macro_block_size=1)
        clip=dict(lane=lane,file=movie.name,sha=hashlib.sha256(movie.read_bytes()).hexdigest(),frames=(n+3)//4,
                  full=bool(good[lane]),placed=bool(actual[:,lane].any()),pose=bool(pose[lane]),xy20=bool(near[lane]),first=stamps[lane].tolist())
""")
native=once(native,'return dict(seed=seed,action_seed=', 'return dict(clip=clip,seed=seed,action_seed=')
compile(native,'native_sampled_carry','exec')
old_job='diag_tower_sample_upper_1640_2222_20261126'
job='diag_tower_sample_green_postlift_%04d_2222_20261126'%it
source=source.replace(old_job,job)
source=source.replace('codex_tower_released_stack_roles_ref095_s1_2222_20261126_r1','codex_tower_green_postlift_stack_s1_2222_20261126_r1')
source=source.replace('Tower-released-StackCube-roles-v1','Tower-released-roles-green-postlift-stack-v1')
source=source.replace('eval_tower_ref_roles_1640_fixed_','eval_tower_green_postlift_%04d_fixed_'%it)
source=source.replace('evaluation_1640.json','evaluation_%04d.json'%it)
source=once(source,"ev['iteration']==1640","ev['reward_version']=='tower_green_postlift_stack_v1' and ev['iteration']==%d"%it)
a=source.index("files={'long_entry.py'");b=source.index("(W/'inputs').mkdir",a)
source=source[:a]+"files={'long_entry.py':"+repr(native)+",'site_entry.py':(D/'site_entry.py').read_text()}\n"+source[b:]
source=once(source,'allowed_gpus=[1,3,4,5,6,7]','allowed_gpus=[3,4,5,6,7]')
source=source.replace('max_runtime_seconds=3600','max_runtime_seconds=7200')
compile(source,'queue_sampled_carry','exec')
(here/('queue_sampled_carry_%04d.py'%it)).write_text(source,'utf8')
score=(here.parent/'score_sample_upper_coverage.py').read_text('utf8').replace(old_job,job)
score=once(score,"if out['status']=='completed':","""if (art/'REPORT.json').is_file():
    partial=json.loads((art/'REPORT.json').read_bytes())
    out['completed_seeds']=len(partial['scenes'])
if out['status']=='completed':""")
score=once(score,"(f[:,5]>0)[None,:] & ordered[None,:]","(f[:,5]>0)[None,:] & (t>=f[None,:,5]) & ordered[None,:]")
score=once(score,"(h['top_load']>.5)&(h['green_grip']<.5)","(h['top_load']>.5)&(h['jaw_clear']>.5)")
score=once(score,'first_examples=near_examples[:20],by_seed=by_seed','first_examples=near_examples[:20],by_seed=by_seed,clips=[dict(seed=s[\'seed\'],**s[\'clip\']) for s in report[\'scenes\'] if s.get(\'clip\')]')
compile(score,'score_sampled_carry','exec')
(here/('score_sampled_carry_%04d.py'%it)).write_text(score,'utf8')
