"""Paired geometric paths on eight recorded paper shapes; no policy actions or training."""
from pathlib import Path
import io,json,sys,zipfile
import numpy as np
import torch
from scipy.spatial import ConvexHull
here=Path(__file__).resolve().parent
project=here.parents[3]
tmp=project/'tmp'
sys.path.extend([str(here.parent),str(tmp/'rear3d_source1130')])
from rear_sweep_reward import rear_geometry, StageLedger, receiving_point
from verify_rear_sweep import vertices
from safe_path import intersects, route_length, coordinates
torch.set_num_threads(1)
class Floor: pass

def path(points):
    samples=[points[0]]
    for a,b in zip(points,points[1:]):
        count=max(1,int(np.ceil(float(torch.linalg.vector_norm(b-a))/.005)))
        samples += [a+(b-a)*i/count for i in range(1,count+1)]
    return samples

def trace(points,make):
    rows=[]; old=StageLedger(torch.zeros(1,dtype=torch.float64)); new=StageLedger(torch.zeros(1,dtype=torch.float64))
    yes=torch.tensor([True]); no=~yes
    def geometry(p):
        g=make(p)
        linear={k:v for k,v in g.items() if k!='route_frame'}
        linear['approach_m']=(g['tip']-g['waypoint']).norm(dim=-1)
        return linear,g
    for step,p in enumerate(path(points)):
        linear,g=geometry(p);frame=g['route_frame']
        hit=intersects(g['route_start'],g['route_start'],*frame[2:])
        if step==0:
            for ledger,geo in [(old,linear),(new,g)]:ledger.reset(torch.tensor([0]),geo)
        else:
            for ledger,geo in [(old,linear),(new,g)]:ledger.step(geo,yes,yes,yes,hit,no)
        rows.append(dict(step=step,position_m=p.tolist(),clear=not hit.item(),straight_pay=old.approach_pay.item(),safe_pay=new.approach_pay.item(),safe_record_m=new.closest_approach_m.item(),ready=g['ready'].item()))
        if hit.item(): break
    return dict(steps=len(rows)-1,first_positive=next((r['step'] for r in rows if r['safe_pay']>1e-7),None),clear=all(r['clear'] for r in rows),ready=rows[-1]['ready'],
                safe_pay=sum(r['safe_pay'] for r in rows),straight_pay=sum(r['straight_pay'] for r in rows),rows=rows)

results=[]
with zipfile.ZipFile(tmp/'rear2_c1319_poses.zip') as z:
    j=json.loads(z.read('VIDEO_RESULT.json'));floor=Floor()
    floor.equations=torch.tensor(ConvexHull(j['pan_floor_xy']).equations,dtype=torch.float64);floor.floor_z=j['pan_floor_z']
    rec=receiving_point(floor);head=vertices(tmp/'rear3d_source1130/runtime/assets/broom_head_collision.obj').double()
    for i in range(8):
        broom,p,pan=torch.from_numpy(np.load(io.BytesIO(z.read(f'poses_{i}.npy')))[0]).double()
        paper=p[:3,3][None];offs=torch.tensor(j['paper_local'][i],dtype=torch.float64)@p[:3,:3].T
        target=(pan[:2,3]+pan[:2,:3]@rec)[None]
        u=torch.nn.functional.normalize(target-paper[:,:2],dim=-1)[0];v=torch.stack((-u[1],u[0]))
        mat=torch.eye(4,dtype=torch.float64)[None]
        mat[0,:2,0]=-v;mat[0,:2,1]=u
        def make(pos):
            m=mat.clone();m[0,:2,3]=paper[0,:2]+pos[0]*u+pos[1]*v;m[0,2,3]=paper[0,2]+pos[2]
            return rear_geometry(m,paper,offs[None],target,head,j['desk_z'],-10.,edge_waypoint=True)
        g=make(torch.zeros(3,dtype=paper.dtype));frame=g['route_frame']
        goal=g['route_goal'][0];_,_,low,high,roof=frame
        assert goal[0]<low[0,0] and make(goal)['ready'].item()
        # Start near the right shoulder on the pan side; all paths in a lane
        # use exactly this same start and final staging target.
        start=torch.stack((high[0,0]+.009,high[0,1]-.012,goal[2]))
        routes={}
        routes['direct']=trace([start,goal],make)
        for name,k,edge in [('side',1,high[0,1]),('over',2,roof[0])]:
            first=start.clone();first[0]=high[0,0]+.0002;first[k]=edge+.0002
            last=goal.clone();last[0]=low[0,0]-.0002;last[k]=edge+.0002
            routes[name]=trace([start,first,last,goal],make)
        direct=routes['direct']
        assert not direct['clear'] and direct['rows'][-1]['safe_pay']==0 and not direct['ready']
        assert direct['rows'][-1]['safe_record_m']==direct['rows'][-2]['safe_record_m']
        for name in ['side','over']:
            r=routes[name]
            assert r['clear'] and r['ready'] and r['safe_pay']>direct['safe_pay'] and r['safe_pay']<=2.00001,(i,name,r['safe_pay'])
        assert routes['side']['first_positive']<=routes['side']['steps']/4,(i,routes['side']['first_positive'])
        # Still translations, the same query issued twice, and subset resets.
        unit=StageLedger(torch.zeros(1,dtype=paper.dtype));unit.reset(torch.tensor([0]),make(start))
        for _ in range(3):
            unit.step(make(start),torch.tensor([True]),torch.tensor([True]),torch.tensor([True]),torch.tensor([False]),torch.tensor([False]))
            assert unit.approach_pay.abs().max()<1e-9
        # Mirror the lateral coordinate; the length is symmetric for mirrored geometry.
        left=start.clone();left[1]=low[0,1]+.012
        first=left.clone();first[0]=high[0,0]+.0002;first[1]=low[0,1]-.0002
        last=goal.clone();last[0]=low[0,0]-.0002;last[1]=low[0,1]-.0002
        mirrored=trace([left,first,last,goal],make)
        assert mirrored['clear'] and mirrored['ready'] and mirrored['first_positive']<=mirrored['steps']/4, (i, {k:v for k,v in mirrored.items() if k!='rows'})
        results.append(dict(lane=i+1,tracks=routes,opposite_side_first_pay=mirrored['first_positive']))
out=dict(source='CP1319 collision meshes and paper/pan poses; constructed fixed-orientation translations, 5 mm controls. Direct ends on first inflated-envelope intersection.',lanes=results)
(here/'ROUTE_CHECK.json').write_text(json.dumps(out,indent=2))
for name in ['direct','side','over']:
    print(name,[(r['tracks'][name]['first_positive'],round(r['tracks'][name]['safe_pay'],3), round(r['tracks'][name]['straight_pay'],3)) for r in results])

