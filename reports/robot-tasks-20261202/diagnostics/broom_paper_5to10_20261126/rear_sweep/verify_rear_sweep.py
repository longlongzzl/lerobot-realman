"""Exercise the reward ledger and test rear waypoints against the 64 saved collision shapes."""
import json
import sys
from pathlib import Path

import torch

from rear_sweep_reward import StageLedger, rear_geometry, receiving_point


def check_ledger(approach_3d=True):
    n = 3
    yes = torch.ones(n, dtype=torch.bool)
    no = ~yes
    def g(score, dist, ready=False, gap=.01):
        distance = torch.full((n,), 1.1-score)
        tip = torch.stack((distance,torch.zeros_like(distance),torch.zeros_like(distance)),dim=1)
        return dict(score=torch.full((n,),score), distance=torch.full((n,),dist),
                    approach_m=distance,tip=tip,waypoint=torch.zeros_like(tip),
                    gap=torch.full((n,),gap),ready=yes & ready,on_table=yes)
    l = StageLedger(torch.zeros(n),approach_3d=approach_3d)
    l.reset(torch.arange(n), g(.1, .2))
    l.step(g(.6,.2),yes,yes,yes,no,no)
    assert torch.allclose(l.approach_pay, torch.full((n,),.75))
    l.step(g(1.,.2,True),yes,yes,yes,torch.tensor([False, True, False]),no)
    assert l.staged.tolist() == [True,False,True] and torch.equal(l.staged,l.clean_stage)
    assert torch.allclose(l.approach_pay,torch.tensor([1.1,0.,1.1]))
    cached=l.approach_pay.clone()
    l.step(g(1.,.2,True),no,no,yes,no,no)
    assert torch.equal(cached,l.approach_pay)
    l.step(g(1.,.19,True),yes,yes,yes,no,no)
    assert not l.staged[1] and not l.push_pay.any() and not l.approach_pay.any()
    l.step(g(.2,.19,gap=.035),yes,yes,yes,no,no)
    l.step(g(1.,.19,True),yes,yes,yes,no,no)
    assert l.staged.all() and not l.clean_stage[1] and l.approach_pay[0]==0
    l.step(g(.3,.14),yes,yes,yes,yes,yes)
    assert torch.allclose(l.push_pay,torch.full((n,),.75))
    l.step(g(.2,.19),yes,yes,yes,no,no)
    l.step(g(.9,.14),yes,yes,yes,yes,yes)
    assert not l.push_pay.any()
    l.step(g(.2,.10),yes,yes,yes,yes,torch.tensor([True,False,True]))
    assert l.push_pay[0]>.59 and l.push_pay[1]==0
    l.step(g(.9,.08),yes,no,yes,yes,yes)
    assert not l.push_pay.any() and torch.allclose(l.closest,torch.full((n,),.10))
    l.reset(torch.tensor([0]), g(.1,.23))
    assert not l.staged[0] and l.staged[1:].all() and l.pushed_m[0]==0 and l.pushed_m[1]>.049
    if approach_3d:
        l.reset(torch.arange(n), g(.1,.2))
        moved_goal = g(.6,.2)
        moved_goal['waypoint'] = g(.1,.2)['tip'] - moved_goal['tip']
        moved_goal['tip'] = g(.1,.2)['tip']
        l.step(moved_goal,yes,yes,yes,no,no)
        assert not l.approach_pay.any()  # only the paper moved


def vertices(path):
    return torch.tensor([[float(x) for x in line.split()[1:4]] for line in Path(path).read_text().splitlines()
                         if line.startswith('v ')])


def check_geometry(baseline):
    from sweep_geometry_v38 import SweepGeometry
    from RM75_sweep_table_v49 import rotation
    runtime=baseline/'runtime'
    geometry=SweepGeometry(runtime/'assets','cpu')
    point=receiving_point(geometry)
    head=vertices(runtime/'assets/broom_head_collision.obj')
    layout=json.loads((runtime/'layout.json').read_text())
    desk=layout['desk_top_z']
    edge=layout['desk_center'][1]-layout['desk_half_xy'][1]
    batches=json.loads((baseline/'evaluations/iteration_1974/EVAL_RESULT.json').read_text())['results']
    key=lambda ds:tuple(round(float(x),8) for x in ds)
    recipes={}
    for path in baseline.rglob('build_*_n8_scene.json'):
        group=json.loads(path.read_text())['recipes']
        recipes[key(x['actual_diameter_m'] for x in group)]=group
    count=0
    for batch in batches:
        initial=batch['initial']
        pp=torch.tensor(initial['paper'])
        pan=torch.tensor(initial['pan'])
        target=pan[:,:2]+(rotation(pan)[:,:2,:]@point)
        world=torch.stack([vertices(r['collision_path'])*r['scale'] for r in recipes[key(initial['diameter_m'])]])@rotation(pp).transpose(1,2)
        direction=torch.nn.functional.normalize(target-pp[:,:2],dim=-1)
        rear=-(world[:,:,:2]*direction[:,None]).sum(-1).amin(1)
        broom=torch.eye(4).repeat(len(pp),1,1)
        broom[:,:2,0]=torch.stack((direction[:,1],-direction[:,0]),-1)
        broom[:,:2,1]=direction
        broom[:,:2,3]=pp[:,:2]-(rear+.010+.0035)[:,None]*direction
        top=pp[:,2]+world[:,:,2].amax(1)
        broom[:,2,3]=torch.maximum(torch.full_like(top,desk+.003),top+.004-head[:,2].min())
        g=lambda: rear_geometry(broom,pp[:,:3],world,target,head,desk,edge)
        ideal=g()
        assert ideal['ready'].all() and torch.allclose(ideal['gap'],torch.full_like(rear,.010),atol=1e-6)
        assert ideal['approach_m'].max() < 1e-6
        delta = broom.new_tensor([.03,-.04,.12])
        broom[:,:3,3] += delta
        assert torch.allclose(g()['approach_m'],torch.full_like(rear,.13),atol=1e-6)
        broom[:,:3,3] -= delta
        broom[:,:2,3]+=direction*.025
        assert not g()['ready'].any()
        broom[:,:2,3]-=direction*.025
        broom[:,2,3]+=.25
        assert not g()['ready'].any()
        count+=len(pp)
    assert count==64
    return count


if __name__=='__main__':
    check_ledger()
    check_ledger(approach_3d=False)
    count=check_geometry(Path(sys.argv[1]))
    print(json.dumps(dict(ledger_passed=True,geometry_waypoints_passed=count,too_close_rejected=count,
                          elevated_waypoints_rejected=count)))
