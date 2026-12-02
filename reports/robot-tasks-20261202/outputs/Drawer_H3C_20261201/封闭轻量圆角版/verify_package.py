from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import sys
import numpy as np
import trimesh

root=Path(__file__).resolve().parent
temp=root.parents[2]/'tmp/h3c_drawer'
sys.path.insert(0,str(temp/'deps'))
import manifold3d as md

def mesh(name):
    m=trimesh.load_mesh(root/'drawer_asset'/(name+'.stl'))
    return md.Manifold(md.Mesh(np.ascontiguousarray(1000*m.vertices,dtype='f'),
                               np.ascontiguousarray(m.faces,dtype=np.uint32)))

def main():
    profiles=json.loads((root/'slice_results.json').read_text())['profile']
    stats=[]
    for f in sorted((temp/'rounded').glob('*/result.json')):
        data=json.loads(f.read_bytes())
        plate=data['sliced_plates'][0]
        assert data['return_code']==0 and not plate['warning_message']
        stats.append(dict(part=f.parent.name,mass_g=plate['filaments'][0]['main_used_g'],
                          s=plate['total_predication'],bbox=plate['objects'][0]['bbox']))
    assert len(stats)==4
    door=mesh('door')
    for lo,hi in [((-144.95,-144.9,.1),(-143.65,-.1,79.95)),
                  ((143.65,-144.9,.1),(144.95,-.1,79.95)),
                  ((-143.8,-144.95,.1),(143.8,-143.65,79.95))]:
        check=md.Manifold.cube(np.subtract(hi,lo)).translate(lo)
        assert (check-door).volume()<.001, 'wall not continuous'
    names=('handle','left_handle_post','right_handle_post')
    handle=md.Manifold.batch_boolean([mesh(n) for n in names],md.OpType.Add)
    assert abs(handle.volume()-trimesh.load_mesh(root/'print/04_rounded_handle.stl').volume)<.1
    for sign in (-1.,1.):
        centre=57*sign
        screw=md.Manifold.cylinder(10.2,2,2,48).rotate((-90,0,0)).translate((centre,-.5,44))
        assert (screw^handle).volume()<.001
        rad=7/np.sqrt(3)
        pts=[[centre+dx+rad*np.cos(a),y,44+rad*np.sin(a)] for y in (5.12,8.32)
             for dx in (0,sign*11) for a in np.arange(6)*np.pi/3]
        assert (md.Manifold.hull_points(pts)^handle).volume()<.001
    fixed=mesh('frame')+mesh('lower_drawer').translate([0,85,4.35])
    ballast=mesh('removable_ballast')
    assert (fixed^ballast).volume()<.01
    moving=door+handle
    peak=max(((fixed+ballast)^moving.translate([0,85+e,98.35])).volume() for e in range(81))
    assert peak<.01
    result=dict(total_g=sum(s['mass_g'] for s in stats),total_hours=sum(s['s'] for s in stats)/3600,
                parts=stats,profile=profiles,three_walls_mm=[80,80,80],max_static_intersection_mm3=peak,
                sweep_ext_mm=[0,80,1],M4_nut_insertion_and_screw_clearance=True,ballast_plate_mm=[120,70,8])
    (root/'slice_results.json').write_text(json.dumps(result,indent=2))
    weights={n:s['mass_g']/1000 for n,s in zip(('frame','lower_drawer','door'),stats[:3])}
    for n in names:weights[n]=stats[3]['mass_g']/1000*mesh(n).volume()/handle.volume()
    (root/'print_mass_kg.json').write_text(json.dumps(weights,indent=2))
    with ZipFile(root/'H3C_圆角把手抽屉_打印包.zip','w',ZIP_DEFLATED) as z:
        for f in sorted((root/'print').glob('*.stl')):z.write(f,'STL/'+f.name)
        for f in sorted((temp/'rounded').glob('*/*.3mf')):
            with ZipFile(f) as source:assert source.testzip() is None and any(n.endswith('.gcode') for n in source.namelist())
            z.write(f,'H3C_3MF/'+f.name)
        for name in ('打印与装配.txt','drawer_preview.png','rounded_handle.png','slice_results.json'):z.write(root/name,name)
    with ZipFile(root/'H3C_圆角把手抽屉_打印包.zip') as z:assert z.testzip() is None and len(z.namelist())==12
    print(result['total_g'],result['total_hours'],weights,peak)

if __name__=='__main__':
    main()
