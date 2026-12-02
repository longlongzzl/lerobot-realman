IT=2441;GROUP='heldout'
from pathlib import Path
import base64,hashlib,json
def obj(p):return json.loads(p.read_bytes())
job='eval_tower_sixstage_home_%04d_%s_22_20261130'%(IT,GROUP)
w=Path('/home/lpy/claude_exp')/job
q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
row=next((r for r in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if r['id']==job),{})
def collect():
    out=dict(status=row.get('status','not_queued'),job=job,iteration=IT,group=GROUP,gpu=row.get('gpu'))
    art=w/'artifacts'
    if out['status']!='completed':
        if out['status'] in ('failed','cancelled','held','stopped'):
            out['reason']=row.get('reason')
            p=Path(row['log'])
            if p.is_file():out['log']=p.read_bytes()[-1700:].decode(errors='replace')
        return out
    rec=obj(Path(row['evaluation_receipt']))
    assert rec['passed'] and rec['training_steps']==rec['optimizer_steps']==0 and rec['episodes']==256 and row['exit_code']==0
    native=Path(rec['native_report']);assert hashlib.sha256(native.read_bytes()).hexdigest()==rec['native_report_sha256']
    r=obj(art/'REPORT.json')
    scenes=r['scenes']
    assert [s['seed'] for s in scenes]==row['scene_seeds'] and r['iteration']==IT and r['model']==obj(w/'recipe.json')['model_digest']
    counters={}
    for s in scenes:
        cs=s['contact_episode_controls']
        assert all(len(x)==32 for x in cs.values())
        for k,v in cs.items():counters[k]=counters.get(k,0)+sum(c>0 for c in v)
    counters['red_grasp']=sum(sum(bool(t) for t in s['first_ticks']['red_grasp3']) for s in scenes)
    for key in ('red_lift10','carried_lower10','carried_green_grasp3','carried_green_lift10','carried_full20'):
        counters[key]=sum(sum(t>0 for t in s['first_ticks'][key]) for s in scenes)
    counters['success']=sum(s['success'] for s in scenes)
    assert counters['success']==obj(native)['successes']
    out.update(episodes=rec['episodes'],counters=counters,model=r['model'])
    if 'paired_release_flags' in scenes[0]:
        flags=scenes[0]['paired_release_flags'].keys()
        out['same_steps_release']={k:sum(sum(s['paired_release_flags'][k]) for s in scenes) for k in flags}
    scene=max(scenes,key=lambda s:tuple(s['clip_criteria']))
    lane=scene['lane'];b=(art/scene['clip']).read_bytes()
    assert hashlib.sha256(b).hexdigest()==scene['clip_sha256']
    out['video']=dict(media=base64.b64encode(b).decode(),sha=scene['clip_sha256'],seed=scene['seed'],lane=lane,
        full=scene['success_flags'][lane],frames=(scene['original_episode_end_steps'][lane]+3)//4)
    return out
print(json.dumps(collect()))

