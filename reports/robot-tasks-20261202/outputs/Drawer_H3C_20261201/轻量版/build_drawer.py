"""Generate millimetre print meshes and metre-scale simulation assets from one design."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]/'tmp/h3c_drawer/deps'))
import manifold3d as md

ASSET = ROOT/'drawer_asset'
PRINT = ROOT/'print'
WIDTH, DEPTH, HEIGHT, WALL = 310., 150., 192., 2.
FRONT = 85.
TRAY_W, TRAY_D, TRAY_H = 304.4, 145., 80.
BAR_W, POST, STANDOFF, BAR_D, BAR_H = 128., 14., 34., 14., 16.
BAR_Z = 44.


def box(x0,x1,y0,y1,z0,z1):
    return md.Manifold.cube((x1-x0,y1-y0,z1-z0)).translate((x0,y0,z0))


def hole(x):
    return md.Manifold.cylinder(64,2.25,2.25,32).rotate((-90,0,0)).translate((x,-8,BAR_Z))


def solid(parts):
    return md.Manifold.batch_boolean(parts, md.OpType.Add)


def as_mesh(obj):
    result=obj.to_mesh()
    mesh=trimesh.Trimesh(np.asarray(result.vert_properties)[:,:3],np.asarray(result.tri_verts),process=True)
    assert mesh.is_watertight and mesh.is_volume and mesh.body_count==1
    return mesh


def xyz(values):
    return ' '.join(f'{v/1000:.8g}' for v in values)


def main():
    ASSET.mkdir(exist_ok=True)
    PRINT.mkdir(exist_ok=True)
    robot=ET.Element('robot',name='h3c_light_handle_drawer')
    for name,color in [('cabinet','0.85 0.85 0.82 1'),('grip','0.18 0.19 0.20 1')]:
        ET.SubElement(ET.SubElement(robot,'material',name=name),'color',rgba=color)
    sizes={}
    def link(name,boxes,obj,print_name=None,back_down=False,material='cabinet',convex=()):
        mesh=as_mesh(obj)
        vis=mesh.copy()
        vis.apply_scale(.001)
        vis.export(ASSET/(name+'.stl'))
        node=ET.SubElement(robot,'link',name=name)
        visual=ET.SubElement(node,'visual')
        ET.SubElement(ET.SubElement(visual,'geometry'),'mesh',filename=name+'.stl')
        ET.SubElement(visual,'material',name=material)
        for a in boxes:
            lo=np.array(a[::2]);hi=np.array(a[1::2])
            coll=ET.SubElement(node,'collision')
            ET.SubElement(coll,'origin',xyz=xyz((hi+lo)/2))
            ET.SubElement(ET.SubElement(coll,'geometry'),'box',size=xyz(hi-lo))
        for index, piece in enumerate(convex):
            slug=f'{name}_convex_{index}.stl'
            hull=as_mesh(piece)
            hull.apply_scale(.001)
            hull.export(ASSET/slug)
            coll=ET.SubElement(node,'collision')
            ET.SubElement(ET.SubElement(coll,'geometry'),'mesh',filename=slug)
        if print_name:
            export_print(mesh,print_name,back_down)

    def export_print(mesh,name,back_down=False):
        m=mesh.copy()
        if back_down:
            angle = -np.pi/2 if back_down=="front" else np.pi/2
            m.apply_transform(trimesh.transformations.rotation_matrix(angle,[1,0,0]))
        m.apply_translation(-m.bounds[0])
        path=PRINT/(name+'.stl')
        m.export(path)
        check=trimesh.load_mesh(path)
        assert check.is_volume and check.body_count==1
        assert (check.extents <= np.array([330,320,325])).all()
        sizes[name]=[round(float(v),2) for v in check.extents]

    def joint(name,parent,child,offset,slide=False):
        j=ET.SubElement(robot,'joint',name=name,type='prismatic' if slide else 'fixed')
        ET.SubElement(j,'parent',link=parent);ET.SubElement(j,'child',link=child)
        ET.SubElement(j,'origin',xyz=xyz(offset))
        if slide:
            ET.SubElement(j,'axis',xyz='0 1 0')
            ET.SubElement(j,'limit',lower='0',upper='.080',effort='80',velocity='.35')
            ET.SubElement(j,'dynamics',damping='.35',friction='.25')

    b=FRONT-DEPTH
    w=WIDTH/2
    # Longitudinal members rise from a common rear frame in the print orientation.
    panels=[(-w,w,b,b+3,z,z+8) for z in (0,93,184)]
    panels += [(x,x+5,b,b+3,0,192) for x in (-155,-82,-2.5,77,150)]
    side_solids=[]
    for side in (-1,1):
        def band(a,bb,ys,yt,zs,zt):
            x0,x1=sorted((side*a,side*bb));return (x0,x1,ys,yt,zs,zt)
        # Tile the side skins with convex strips around four diamond windows.
        breaks=[b,-60,-28,4,12,44,76,FRONT]
        def window(y):
            return 33*max(0,1-min(abs(y+28),abs(y-44))/32)
        def spans(y):
            h=window(y)
            return [(0,48-h),(48+h,147-h),(147+h,192)]
        for lo,hi in zip(breaks,breaks[1:]):
            for s0,s1 in zip(spans(lo),spans(hi)):
                pts=[[side*x,y,z] for x in (153.65,155)
                     for y,interval in [(lo,s0),(hi,s1)] for z in interval]
                side_solids.append(md.Manifold.hull_points(pts))
        panels += [band(147,155,b,FRONT,0,2.6),
                   band(147,155,b,FRONT-3,189.4,192),
                   band(143,155,b,FRONT-3,181.5,189.5),
                   band(145,155,b,FRONT,95.4,98),
                   band(153,155,b,FRONT,98,114.8),
                   band(147,155,b,FRONT-5,113.5,116),
                   band(142,155,b,FRONT-2,44-3.5,44+3.5)]
    # Slotted shelf, elevated above the feet so ties can pass underneath it.
    for x in (-82,-53,-24,5,34,63):
        panels += [(x,x+19,b,b+104,6,8.2)]
        panels += [(x+7,x+12,b,b+14,0,6),(x+7,x+12,b+89,b+104,0,6)]
        pts=[[xx,yy,zz] for xx in (x+7,x+12)
             for yy,zz in ((b+82,6),(b+89,0),(b+89,6))]
        side_solids.append(md.Manifold.hull_points(pts))
    for x in (-84,82):
        panels += [(x,x+2,b,b+104,6,15)]
    # Reinforce front mounting holes over the last 12 mm of each long boss.
    def y_bore(x,z,y,length,radius):
        return md.Manifold.cylinder(length,radius,radius,32).rotate((-90,0,0)).translate((x,y,z))
    frame=solid([box(*a) for a in panels]+side_solids)
    for x in (-147,147):frame-=y_bore(x,44,FRONT-15,17,1.3)
    for x in (-148,148):frame-=y_bore(x,185.5,FRONT-17,17,1.3)
    trim_box=(-153,153,FRONT-3,FRONT,181,191)
    trim=box(*trim_box)
    for x in (-148,148):trim-=y_bore(x,185.5,FRONT-4,6,1.7)
    export_print(as_mesh(frame),'01_frame_back_down',True)
    export_print(as_mesh(trim),'05_top_crossbar','front')
    link('frame',panels+[trim_box],solid([frame,trim]),convex=side_solids)
    w=TRAY_W/2
    # Fixed, removable front cover. The ballast rests on the frame, not on this cover.
    cover=[(-w,w,-1.35,0,0,87),(-w,w,-2,-.9,0,4),(-w,w,-2,-.9,83,87)]
    for xx in (-147,147):cover += [(xx-4,xx+4,-2,0,36,44)]
    face=solid([box(*a) for a in cover])
    for x in (-147,147):face-=y_bore(x,44-4.35,-4,7,1.7)
    link('lower_drawer',cover,face,'02_lower_front',back_down='front')
    joint('lower_drawer_fixed','frame','lower_drawer',(0,FRONT,4.35))
    # The upper drawer runs on captured side rails. Only the front and runners
    # need to be solid for the robot's handle task.
    tray=[(-w,w,-1.6,0,0,TRAY_H),
          (-w,w,-5,0,0,3),(-w,w,-145,-140,0,3),
          (-w,w,-78,-73,0,2.3),
          (-w,-w+3,-TRAY_D,0,0,14),(w-3,w,-TRAY_D,0,0,14),
          (-2,2,-TRAY_D,0,0,2.3),
          (-71,71,-3.4,-1.2,35,53)]
    for x in (-57,57):tray += [(x-4,x+4,-3.4,-1.2,0,53)]
    raw=solid([box(*a) for a in tray])
    x=BAR_W/2-POST/2
    bores=hole(x)+hole(-x)
    link('door',tray,raw-bores,'03_working_drawer')
    joint('door_joint','frame','door',(0,FRONT,98.35),True)
    z0,z1=BAR_Z-BAR_H/2,BAR_Z+BAR_H/2
    # Segment at the inner faces so only contacts on the free span count as grasps.
    clear=BAR_W/2-POST
    bar=(-clear,clear,STANDOFF,STANDOFF+BAR_D,z0,z1)
    link('handle',[bar],box(*bar),material='grip')
    joint('handle_fixed','door','handle',(0,0,0))
    pieces=[box(*bar)]
    for name,lo,hi in [('left_handle_post',-BAR_W/2,-clear),('right_handle_post',clear,BAR_W/2)]:
        a=(lo,hi,0,STANDOFF+BAR_D,z0,z1)
        segment=box(*a)-bores
        pieces.append(segment)
        link(name,[a],segment,material='grip')
        joint(name+'_fixed','door',name,(0,0,0))
    export_print(as_mesh(solid(pieces)),'04_bridge_handle')
    ET.indent(robot)
    ET.ElementTree(robot).write(ASSET/'drawer.urdf',encoding='utf-8',xml_declaration=True)
    design=dict(h3c_build_mm=[330,320,325],housing_mm=[WIDTH,DEPTH,HEIGHT],
                assembled_mm=[WIDTH,DEPTH+STANDOFF+BAR_D,HEIGHT],free_span_mm=2*clear,
                rear_clearance_mm=STANDOFF,bar_section_depth_height_mm=[BAR_D,BAR_H],
                bolt_pitch_mm=2*x,hole_diameter_mm=4.5,handle_query_m=[0,(STANDOFF+BAR_D/2)/1000,BAR_Z/1000],
                side_clearance_mm=round((WIDTH-2*WALL-TRAY_W)/2,2),print_bounds_mm=sizes)
    (ROOT/'dimensions.json').write_text(json.dumps(design,indent=2))
    print(json.dumps(design))


if __name__=='__main__':
    main()
