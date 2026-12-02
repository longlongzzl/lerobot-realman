"""Test the actual target and release reward from the new policy's own natural green grasps."""
import ast
from pathlib import Path
here=Path(__file__).resolve().parent
def value(source,name):
    return next(n.value for n in ast.parse(source).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')==name)
def once(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)

source=(here.parent/'queue_natural_green_release.py').read_text('utf8')
bundle=value(source,'files')
items={key.value:v.value for key,v in zip(bundle.keys,bundle.values) if isinstance(v,ast.Constant)}
native=items['long_entry.py'];ik=items['ik_fast.py']
native=once(native,"'tcp_x','tcp_y','tcp_z']","'tcp_x','tcp_y','tcp_z','red_x','red_y','red_z','blue_x','blue_y','blue_z','base_pose','jaw_clear','red_up_z','green_red_N']")
native=once(native,'diagnostics,green.pose.p,u.agent.tcp.pose.p],dim=1)',
    "diagnostics,green.pose.p,u.agent.tcp.pose.p,red.pose.p,blue.pose.p,torch.stack([info['ab_current'],~u._compute_contact_mask(u.gripper_links,green),1-2*red.pose.q[:,1:3].square().sum(1),u.scene.get_pairwise_contact_forces(green,red).norm(dim=1)],dim=1)],dim=1)")
native=once(native,'return dict(seed=seed,assist=assist,episodes=32,',
    "values=np.stack(trace)\n    success=int(((times[:,4]>0).cpu().numpy() & ((values[:,:,fields.index('success')]>.5)&(values[:,:,fields.index('active')]>.5)).any(0)).sum())\n    return dict(seed=seed,assist=assist,episodes=32,success=success,")
compile(native,'guided_target_and_actual_release','exec')
queue=(here/'queue_carry_eval_1394_fixed.py').read_text('utf8')
prev=value(queue,'native_code').value
queue=once(queue,'native_code='+repr(prev),"ik=write('ik_fast.py',"+repr(ik)+")\nnative_code="+repr(native))
queue=once(queue,"job='eval_tower_green_postlift_1394_fixed_2222_20261126'","job='eval_tower_guided_place_1394_2222_20261127'")
queue=once(queue,'source_files=[D/',"source_files=[ik,D/")
queue=once(queue,"evaluation_episodes=32*len(recipe['seeds'])","evaluation_episodes=2*32*len(recipe['seeds'])")
queue=once(queue,'max_runtime_seconds=1800','max_runtime_seconds=3300')
queue=once(queue,"method='Deterministic frozen post-lift reward PPO from HOME, '+group+' scenes, ordered lower-to-upper physical scoring'",
    "method='Matched feasibility test after a naturally learned green lift. Guide the arm to the physical red target in both conditions. Compare the native jaw with opening at the target.'")
queue=once(queue,"success_metric='original episode-end simultaneous full tower'","success_metric='assisted full physical tower after ordered green lift, released and supported for 20 controls'")
compile(queue,'queue_guided_place','exec')
(here/'queue_guided_place_1394.py').write_text(queue,'utf8')
score=(here.parent/'score_natural_green_release.py').read_text('utf8')
score=once(score,'diag_tower_natural_green_release_1640_2222_20261126','eval_tower_guided_place_1394_2222_20261127')
score=once(score,'diag_tower_vertical_carry_1640_2222_20261126_r2','eval_tower_height_contact_1394_2222_20261127')
score=once(score,'groups=[{(s',"""fixed=Path('/data4/py/eval_tower_green_postlift_1394_fixed_2222_20261126/artifacts')
formal=json.loads((fixed/'REPORT.json').read_bytes())
assert formal['model']==reps[0]['model']
for folder,episodes in [(art,512),(base,512),(fixed,256)]:
    receipt=json.loads((folder/'EVALUATION_RECEIPT.json').read_bytes())
    assert receipt['passed'] and receipt['episodes']==episodes and receipt['training_steps']==receipt['optimizer_steps']==0
groups=[{(s""")
score=once(score,"    return dict(whole=bool","""    free=(g['jaw_clear'][j:,i]>.5) if 'jaw_clear' in g else (g['good'][j:,i]>.5)
    shift=1000*np.hypot(g['red_x'][j:,i]-g['red_x'][j-1,i],g['red_y'][j:,i]-g['red_y'][j-1,i])
    terminal=live&(g['success'][j:,i]>.5)
    proper=bool(terminal.any() and all(first) and first==sorted(first))
    low=live&grip&(g['base_pose'][j:,i]>.5)&loaded&(xy>.020*1000)&(z<0)
    return dict(proper_full=proper,side_contact=bool(low.any()),
        red_shift_at_full_mm=float(shift[np.flatnonzero(terminal)[0]]) if proper else None,whole=bool""")
score=once(score,'live&pose&loaded&~grip&lower','live&pose&loaded&free&lower')
score=once(score,"        row=dict(seed=seed,lane=i,matched=False)","""        fs=next(sc for sc in formal['scenes'] if sc['seed']==seed)
        f=[fs['first_ticks'][k][i] for k in ('red_grasp3','red_lift10','carried_lower10','carried_green_grasp3','carried_green_lift10')]
        if not all(f) or f!=sorted(f):continue
        assert fs['first_rgb_sha256'][i]==ref['initial_rgb'][i]
        row=dict(seed=seed,lane=i,matched=False)""")
score=once(score,"row['matched_release']=bool(at and bt and same_obs(at,bt)","row['matched_release']=bool(at and bt and same_obs(at,bt) and np.allclose(at['mu'],bt['mu'],atol=2e-5)")
score=once(score,"'placed','good','whole','ordered'","'placed','good','whole','ordered','proper_full','side_contact'")
score=once(score,"out['scenes']=len", "out['completed_seeds']=len")
compile(score,'score_guided_placement','exec')
(here/'score_guided_place_1394.py').write_text(score,'utf8')
