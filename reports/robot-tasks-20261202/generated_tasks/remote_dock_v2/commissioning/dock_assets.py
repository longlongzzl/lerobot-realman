"""Shared printable and rigid-body geometry. All construction dimensions are millimetres."""
import argparse
import json
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import ConvexHull, Delaunay

LENGTH, WIDTH, THICK = 138., 42., 28.
HEIGHT, FLOOR = 62., 6.
OUT = Path(r'D:\codex_project\机器人\generated_tasks\remote_dock_v2')

def rounded(length, width, radius, z):
    result=[]
    for k,(sx,sy) in enumerate(((1,1),(-1,1),(-1,-1),(1,-1))):
        for a in np.linspace(k*np.pi/2,(k+1)*np.pi/2,8):
            result.append([sx*(length/2-radius)+radius*np.cos(a),sy*(width/2-radius)+radius*np.sin(a),z])
    return np.array(result)

def rect(x,y,z):
    return np.array([[i*x/2,j*y/2,z] for i,j in ((1,1),(-1,1),(-1,-1),(1,-1))])

def ring(x,y,z,r):
    t=np.arange(24)*(2*np.pi/24)
    return np.column_stack([x+r*np.cos(t),y+r*np.sin(t),np.full(24,z)])

def surface(rings, cap_start=True, cap_end=True):
    n=len(rings[0])
    faces=[]
    for i in range(len(rings)-1):
        for j in range(n):
            a=i*n+j; b=i*n+(j+1)%n
            faces.extend(([a,b,b+n],[a,b+n,a+n]))
    if cap_start:
        faces.extend([0,k+1,k] for k in range(1,n-1))
    if cap_end:
        s=(len(rings)-1)*n
        faces.extend([s,s+k,s+k+1] for k in range(1,n-1))
    return trimesh.Trimesh(np.vstack(rings),faces,process=False)

def remote():
    outline=[rounded(LENGTH-2*b,WIDTH-2*b,7-b,z) for z,b in ((-14,1.6),(-12.4,0),(12.4,0),(14,1.6))]
    buttons=[(50,-10,4.1),(50,10,3.3),(28,0,9.8)]
    buttons += [(x,y,3.2) for x in (5,-7,-19,-31,-43) for y in (-10,0,10)]
    top=[outline[-1]]
    meshes=[surface(outline,cap_end=False)]
    solids=[np.vstack(outline)]
    for x,y,r in buttons:
        base=ring(x,y,14,r)
        inner=ring(x,y,15.2,r-.45)
        top.append(base)
        meshes.append(surface([base,inner],cap_start=False))
        solids.append(np.vstack([base,inner]))
    verts=np.vstack(top)
    tri=Delaunay(verts[:,:2]).simplices
    middle=verts[tri].mean(1)
    keep=np.ones(len(tri),dtype=bool)
    for x,y,r in buttons:
        keep &= (middle[:,0]-x)**2+(middle[:,1]-y)**2 > (r*np.cos(np.pi/24))**2
    meshes.append(trimesh.Trimesh(verts,tri[keep],process=False))
    m=trimesh.util.concatenate(meshes)
    m.merge_vertices()
    return m,solids

def dock():
    # Socket thickness along local X, controller width along local Y.
    outer=[rect(82,86,0),rect(82,86,4),rect(60,68,10),rect(50,66,62)]
    inner=[rect(41,58,62),rect(35,52,54),rect(35,52,6)]
    # Independent convex walls, sharing the exact inner planes of the printable mesh.
    m=surface(outer+inner)
    levels=[(outer[0],None),(outer[1],None),
            (rect(82-22/3,80,6),inner[-1]),(outer[2],rect(35,52,10)),
            (rect(60-10*44/52,68-2*44/52,54),inner[1]),(outer[3],inner[0])]
    solids=[np.vstack([levels[0][0],levels[1][0]]),np.vstack([levels[1][0],levels[2][0]])]
    for (o,a),(p,b) in zip(levels[2:],levels[3:]):
        for i in range(4):
            edge=[i,(i+1)%4]
            solids.append(np.vstack([r[edge] for r in (o,a,p,b)]))
    return m,solids

def export(out):
    out.mkdir(parents=True,exist_ok=True)
    report={}
    for name,build in [('remote',remote),('dock',dock)]:
        mesh,coll=build()
        mesh.fix_normals()
        assert mesh.is_volume and mesh.is_watertight and mesh.body_count==1, (name,mesh.euler_number,mesh.is_watertight)
        mesh.apply_translation([0,0,-mesh.bounds[0,2]])
        path=out/f'{name}_mm.stl'
        mesh.export(path)
        check=trimesh.load_mesh(path)
        assert check.is_volume and check.body_count==1
        # Simulation uses the object's centre frame. Collision OBJs are in metres.
        loc=out/'assets'/name
        loc.mkdir(parents=True,exist_ok=True)
        for i,v in enumerate(coll):
            trimesh.convex.convex_hull(v*.001).export(loc/f'hull_{i:02d}.obj')
        render=build()[0]
        render.fix_normals()
        render.apply_scale(.001)
        render.export(out/'assets'/f'{name}.obj')
        report[name]=dict(size_mm=check.extents.tolist(),watertight=bool(check.is_watertight),
                          solids=int(check.body_count),volume_cm3=check.volume/1000,collision_hulls=len(coll))
    (out/'mesh_check.json').write_text(json.dumps(report,indent=2))
    print(report)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=OUT)
    export(parser.parse_args().out)
