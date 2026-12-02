"""Exercise both seed paths, scaled mesh endpoints, reset support and pan geometry."""
import ast
import json
import sys
from pathlib import Path
import numpy as np
import torch
import trimesh
from scipy.optimize import linprog
from scipy.spatial.distance import pdist
import sapien
from paper_randomization import PaperDR, load_obj, sample_paper, write_mesh
from paper_size_profile import DIAMETER_M, tabletop_xy
from sweep_geometry_v38 import SweepGeometry


def verify(root):
    assets=root/'runtime/assets'
    plan=json.loads((root/'TRAINING_PLAN.json').read_text())
    assert tuple(plan['diameter_m'])==DIAMETER_M
    assert 'paper_dr' in (root/'train.py').read_text()
    code=ast.parse((root/'runtime/RM75_sweep_table_v55.py').read_text())
    constants={n.targets[0].id:ast.literal_eval(n.value) for n in code.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and isinstance(n.value,ast.Tuple)}
    layout=json.loads((root/'runtime/layout.json').read_text())
    bounds=constants['PAPER_BOUNDS'];center=constants['DESK_CENTER'];half=layout['desk_half_xy']
    base,_=load_obj(assets/'paper_ball.obj')
    geom=SweepGeometry(assets, 'cpu')
    eq=geom.equations.numpy().astype(float)
    constraints=np.column_stack([eq[:,:2],np.ones(len(eq))])
    def best_margin(extent):
        sol=linprog([0,0,-1],A_ub=constraints,b_ub=-eq[:,2]-extent,bounds=[(None,None)]*3,method='highs')
        assert sol.success
        return sol.x
    _,_,radius=best_margin(0.)
    material=sapien.physx.PhysxMaterial(.12,.08,0)
    legacy=trimesh.load(assets/'paper_ball.glb',force='mesh')
    samples={}; mass=[]; margins=[]; cooked_error=[]; visual_error=[]; fixed_count=0
    for mode,seed in [('train',20261117),('eval',20261112)]:
        diam=[]
        for fixed in [None,*DIAMETER_M]:
            cfg=PaperDR(seed=seed) if fixed is None else PaperDR(seed=seed,diameter_min_m=fixed,diameter_max_m=fixed)
            for i in range(256 if fixed is None else 16):
                v,f,rec=sample_paper(base,cfg,1,i)
                scale=rec['scale'];scaled=v*scale
                measured=pdist(scaled).max()
                assert .05-1e-10<=measured<=.10+1e-10 and abs(measured-rec['diameter_m'])<1e-10
                if fixed is None:
                    diam.append(measured*100);mass.append(rec['collision_mass_expected_kg']*1000)
                else:
                    fixed_count+=1
                    assert abs(measured-fixed)<1e-10
                # Test all four corners of the actual legal reset region, including the near desk lip.
                draws=torch.tensor([[0,0],[0,1],[1,0],[1,1]],dtype=torch.float32)
                actual=tabletop_xy(draws,bounds,center,half,torch.tensor(v,dtype=torch.float32)[None].expand(4,-1,-1),torch.full((4,),scale)).numpy()
                xy=actual[:,None,:]+scaled[None,:,:2]
                assert (xy>=np.array(center[:2])-half-1e-6).all() and (xy<=np.array(center[:2])+half+1e-6).all()
                if fixed is not None:
                    margin=best_margin((scaled[:,:2]@eq[:,:2].T).max(0))
                    placed=scaled.copy();placed[:,:2]+=margin[:2];placed[:,2]+=geom.floor_z-placed[:,2].min()
                    assert bool(geom.pan_contains(torch.tensor(placed,dtype=torch.float32)[None])[0])
                    if fixed==DIAMETER_M[1]:margins.append(margin[2]*1000)
                    obj=assets/'paper_ball.obj' if rec['legacy_geometry'] else write_mesh(root/'tmp/size_verify_mesh',v,f)[0]
                    shape=sapien.physx.PhysxCollisionShapeConvexMesh(str(obj),np.full(3,scale,dtype=np.float32),material)
                    cooked=float(pdist(np.asarray(shape.vertices)*np.asarray(shape.scale)).max())
                    visual_vertices=legacy.vertices if rec['legacy_geometry'] else load_obj(obj)[0]
                    visible=float(pdist(visual_vertices*scale).max())
                    cooked_error.append(abs(cooked-measured)*1000);visual_error.append(abs(visible-measured)*1000)
        samples[mode]=dict(count=len(diam),min_cm=min(diam),max_cm=max(diam),mean_cm=np.mean(diam))
    assert max(cooked_error)<.5 and max(visual_error)<.5
    return dict(seed_samples=samples,endpoint_meshes=fixed_count,largest_collision_diameter_error_mm=max(cooked_error),
                largest_visual_diameter_error_mm=max(visual_error),inscribed_circle_cm=200*radius,
                tightest_tested_10cm_edge_clearance_mm=min(margins),mass_sample_range_g=[min(mass),max(mass)],
                source_reward=plan['reward_repair'],physics_rollouts=0,ppo_updates=0)
if __name__=='__main__':
    print(json.dumps(verify(Path(__file__).resolve().parent)))

