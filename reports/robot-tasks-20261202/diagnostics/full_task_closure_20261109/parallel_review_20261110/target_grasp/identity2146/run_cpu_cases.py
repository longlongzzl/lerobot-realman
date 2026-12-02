"""CPU fixtures are fabricated pixels; these are NOT renderer or real-camera tests."""
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
from rgb_instance_tracker import SelectedInstance,DEFAULTS
P=Path(__file__).resolve().parent
def fixture(case,t):
    rgb=np.full((128,128,3),95,np.uint8);ids=np.zeros((128,128),np.uint8)
    def box(y,x,color,identity):rgb[y-4:y+4,x-4:x+4]=color;ids[y-4:y+4,x-4:x+4]=identity
    orange=[230,90,20];blue=[20,50,230]
    y,x=64,64;d=(64,105);color=orange
    if case=='motion':y+=t;x+=t
    if case=='ambiguity' and t>=3:x=56;d=(64,72)
    if case=='appearance' and t>=3:color=blue
    hidden=case=='occlusion' and 3<=t<=5
    if not hidden:box(y,x,color,2 if case=='indistinguishable_replacement' and t>=3 else 1)
    if case!='indistinguishable_replacement' or t<3:box(*d,orange,2)
    box(24,24,blue,3)
    return rgb,ids
out=[]
for case in ('motion','ambiguity','occlusion','appearance','indistinguishable_replacement'):
    track=SelectedInstance('object');goal=SelectedInstance('goal');rows=[]
    for t in range(8):
        rgb,gt=fixture(case,t)
        a=track.initialize(rgb,[64,64],scene=case,epoch=0) if t==0 else track.observe(rgb,scene=case,epoch=0,frame=t)
        g=goal.initialize(rgb,[24,24],scene=case,epoch=0) if t==0 else goal.observe(rgb,scene=case,epoch=0,frame=t)
        # Evaluation label read after the RGB decision. Never passed to tracker.
        purity=None
        if a['selected_component']:
            c=next(c for c in track._candidates(rgb) if c['bbox']==a['selected_component']['bbox'])
            purity=float(np.mean([gt[y,x]==1 for y,x in c['pixels']]))
        rows.append(dict(frame=t,object=a,goal=g,selected_true_identity_fraction=purity))
    expected={'motion':'tracked','ambiguity':'ambiguous','occlusion':'lost_or_occluded_or_appearance_changed','appearance':'lost_or_occluded_or_appearance_changed','indistinguishable_replacement':'tracked'}[case]
    assert rows[3]['object']['status']==expected
    assert all(r['goal']['status'] in ('selected','tracked') for r in rows)
    if case in ('ambiguity','occlusion','appearance'):assert all(r['object']['status']=='latched_no_reassociation' for r in rows[4:])
    if case=='indistinguishable_replacement':assert all(r['selected_true_identity_fraction']==0 for r in rows[3:])
    out.append(dict(case=case,scope='fabricated CPU pixels, not native/real video',rows=rows))
(P/'CPU_FIXTURE_ROWS.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
rgb,_=fixture('motion',0);track=SelectedInstance('object');track.initialize(rgb,[64,64],scene='one',epoch=0)
assert track.observe(rgb,scene='another',epoch=0,frame=1)['status']=='stale_or_reset'
r7=[];track=SelectedInstance('object')
for i in range(67):
    rgb=np.frombuffer((P.parent/'frames'/('%04d.rgb'%i)).read_bytes(),np.uint8).reshape(128,128,3)
    try:a=track.initialize(rgb,[112,113],scene='R7_original_DR',epoch=0) if i==0 else track.observe(rgb,scene='R7_original_DR',epoch=0,frame=i)
    except ValueError as e:a=dict(frame=i,status='initial_selection_refused',error=str(e));r7.append(a);break
    r7.append(a)
(P/'R7_APPEARANCE_ROWS.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in r7),encoding='utf-8')
result=dict(config=DEFAULTS,fixture_cases=5,fixture_frames=40,fixture_expectations_passed=True,indistinguishable_replacement_false_accepts=5,meaning='single visible lookalike replacement is not observable from these RGB pixels; tracker is not a general identity solution',freshness_rejection_passed=True,r7_existing_frames_examined=len(r7),r7_status_counts={s:sum(r['status']==s for r in r7) for s in set(r['status'] for r in r7)},r7_first_refusal=next((r for r in r7 if r.get('blocked') or r['status']=='initial_selection_refused'),None),new_native_calls=0,new_environment_controls=0)
(P/'CPU_CASE_RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
