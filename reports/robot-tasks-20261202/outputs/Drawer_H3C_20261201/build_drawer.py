"""Generate millimetre print meshes and metre-scale simulation assets from one design."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]/'tmp/h3c_drawer/deps'))
import manifold3d as md

ASSET = ROOT/'drawer_asset'
PRINT = ROOT/'print'
WIDTH, DEPTH, HEIGHT, WALL = 310., 252., 192., 4.
FRONT = 85.
TRAY_W, TRAY_D, TRAY_H = 300.4, 247., 87.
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
    robot=ET.Element('robot',name='h3c_wide_handle_drawer')
    for name,color in [('cabinet','0.85 0.85 0.82 1'),('grip','0.18 0.19 0.20 1')]:
        ET.SubElement(ET.SubElement(robot,'material',name=name),'color',rgba=color)
    sizes={}
    def link(name,boxes,obj,print_name=None,back_down=False,material='cabinet'):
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
        if print_name:
            export_print(mesh,print_name,back_down)

    def export_print(mesh,name,back_down=False):
        m=mesh.copy()
        if back_down:
            m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))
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
    panels=[(-w,-w+WALL,b,FRONT,0,HEIGHT),(w-WALL,w,b,FRONT,0,HEIGHT),
            (-w+WALL,w-WALL,b,b+WALL,0,HEIGHT)]
    panels.extend([(-w+WALL,w-WALL,b+WALL,FRONT,z,z+WALL) for z in (0,94,188)])
    link('frame',panels,solid([box(*a) for a in panels]),'01_cabinet_back_down',True)
    w=TRAY_W/2
    tray=[(-w,w,-TRAY_D,0,0,WALL),(-w,w,-WALL,0,WALL,TRAY_H),
          (-w,w,-TRAY_D,-TRAY_D+WALL,WALL,TRAY_H),
          (-w,-w+WALL,-TRAY_D+WALL,-WALL,WALL,TRAY_H),
          (w-WALL,w,-TRAY_D+WALL,-WALL,WALL,TRAY_H)]
    raw=solid([box(*a) for a in tray])
    link('lower_drawer',tray,raw,'02_lower_tray')
    joint('lower_drawer_fixed','frame','lower_drawer',(0,FRONT,4.35))
    x=BAR_W/2-POST/2
    bores=hole(x)+hole(-x)
    link('door',tray,raw-bores,'03_upper_tray')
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
