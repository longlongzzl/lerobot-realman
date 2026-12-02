"""Bind the existing height-only diagnostic to the new policy's observed side contacts."""
import ast
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
it=int(sys.argv[1]) if len(sys.argv)>1 else 984
suffix='%04d'%it
def literal(source,name):
    return next(n.value for n in ast.parse(source).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')==name)
def once(source,a,b):
    assert source.count(a)==1,a
    return source.replace(a,b)

old=(here.parent/'queue_vertical_carry.py').read_text('utf8')
native=literal(old,'files').values[0].value
native=once(native,"'tcp_x','tcp_y','tcp_z']","'tcp_x','tcp_y','tcp_z','red_x','red_y','red_z','blue_x','blue_y','blue_z','base_pose','green_red_N','red_up_z']")
native=once(native,'c,green.pose.p,u.agent.tcp.pose.p],dim=1)',
    "c,green.pose.p,u.agent.tcp.pose.p,red.pose.p,blue.pose.p,torch.stack([info['ab_current'],u.scene.get_pairwise_contact_forces(green,red).norm(dim=1),1-2*red.pose.q[:,1:3].square().sum(1)],dim=1)],dim=1)")
native=once(native,'return dict(seed=seed,assist=assist,episodes=32,',
    "success=int(((times[:,4]>0).cpu().numpy() & ((np.stack(trace)[:,:,fields.index('success')]>.5)&(np.stack(trace)[:,:,fields.index('active')]>.5)).any(0)).sum())\n    return dict(seed=seed,assist=assist,episodes=32,success=success,")
compile(native,'height_and_red_contact','exec')
q=(here/('queue_carry_eval_'+suffix+'_fixed.py')).read_text('utf8')
previous_native=literal(q,'native_code').value
q=once(q,'native_code='+repr(previous_native),'native_code='+repr(native))
q=once(q,"job='eval_tower_green_postlift_"+suffix+"_fixed_2222_20261126'","job='eval_tower_height_contact_"+suffix+"_2222_20261127'")
q=once(q,'evaluation_episodes=32*len(recipe[\'seeds\'])','evaluation_episodes=2*32*len(recipe[\'seeds\'])')
q=once(q,'max_runtime_seconds=1800','max_runtime_seconds=3300')
q=once(q,"method='Deterministic frozen post-lift reward PPO from HOME, '+group+' scenes, ordered lower-to-upper physical scoring'",
    "method='Compare frozen native HOME actions to a bounded upward correction only after an actual green lift; measure low side contacts and red displacement for matched starts'")
q=once(q,"success_metric='original episode-end simultaneous full tower'",
    "success_metric='ordered, released and supported full tower for 20 controls in each native or assisted arm'")
compile(q,'queue_height_contact','exec')
(here/('queue_matched_height_'+suffix+'.py')).write_text(q,'utf8')
if it!=984:
    score=(here/'score_matched_height_0984.py').read_text('utf8')
    score=once(score,'height_contact_0984_','height_contact_'+suffix+'_')
    score=once(score,'postlift_0984_fixed_','postlift_'+suffix+'_fixed_')
    compile(score,'score_matched_height','exec')
    (here/('score_matched_height_'+suffix+'.py')).write_text(score,'utf8')
