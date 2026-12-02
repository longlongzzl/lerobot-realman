"""Save native actor inputs and independent segmentation boxes on its actual green holds."""
import ast
from pathlib import Path

here=Path(__file__).resolve().parent
source=(here/'queue_carry_contacts_2050.py').read_text('utf8')
old='eval_tower_green_postlift_2050_fixed_2222_20261126'
job='eval_tower_held_visual_2050_2222_20261127'
assert source.count(old)==1
source=source.replace(old,job)
native=next(n.value.value for n in ast.parse(source).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='native_code')
def change(a,x,y):
    assert a.count(x)==1,x
    return a.replace(x,y)
recorded=change(native,'    contact_ledger=[]',"""    contact_ledger=[]
    views={k:[] for k in ('tick','lane','rgb','state','action','private','boxes')}""")
marker='            if t==0:\n                first_actions=action.cpu().tolist()'
recorded=change(recorded,marker,"""            if t and t%4==0:
                ids=torch.where(active & supported & green_held_before & (first['carried_green_lift10']>0) & (obs['state'][:,22]>.5))[0]
                if len(ids):
                    labels=('cube_a','cube_b','cube_c')
                    boxes=torch.stack([info['roi_bbox_0_'+k][ids] for k in labels],dim=1)
                    values=dict(tick=torch.full_like(ids,t),lane=ids,rgb=obs['rgb_0'][ids],
                        state=obs['state'][ids],action=action[ids],private=info['full_private_state'][ids],boxes=boxes)
                    for key,value in values.items():
                        views[key].append(value.detach().cpu().numpy().copy())
"""+marker)
marker='            upper_trace.append(torch.stack((active,supported,green,clearance,target_xy,offset[:,2],'
recorded=change(recorded,marker,'            green_held_before=green.detach().clone()\n'+marker)
marker='    return scene'
recorded=change(recorded,marker,"""    if views['tick']:
        path=art/('held_views_%s.npz'%seed)
        np.savez_compressed(path,**{k:np.concatenate(v) for k,v in views.items()})
        scene.update(held_views=path.name,held_views_sha=hashlib.sha256(path.read_bytes()).hexdigest())
"""+marker)
compile(recorded,'record_held_actor_inputs','exec')
source=change(source,'native_code='+repr(native),'native_code='+repr(recorded))
source=change(source,'with passive contact and payment readback','with passive actor input and segmentation readback on genuine upper holds')
compile(source,'queue_held_visual','exec')
(here/'queue_held_visual_2050.py').write_text(source,'utf8')
(here/'check_held_visual_2050.py').write_text((here/'check_carry_eval_2050_fixed.py').read_text('utf8').replace(old,job),'utf8')
