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
TRAY_W, TRAY_D, TRAY_H = 304.4, 145., 87.
BIN_HALF_WIDTH, BIN_WALL, BIN_HEIGHT = 145.0, 1.4, 80.0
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


def rounded_handle():
    """Sweep a rounded section along a tangent U, in the drawer coordinate system."""
    edge_radius, bend_radius = 5., 12.
    post_x = (BAR_W - POST) / 2
    bar_y = STANDOFF + BAR_D / 2
    tangent_x = post_x - bend_radius
    tangent_y = bar_y - bend_radius

    # Four short flats between radius-5 quadrants. The top/bottom flats are
    # 4 mm wide, which gives parallel pads a bearing face and the print a bed face.
    section = []
    for quarter, (sx, sz) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        for angle in np.linspace(quarter*np.pi/2, (quarter+1)*np.pi/2, 13):
            section.append((sx*(BAR_D/2-edge_radius) + edge_radius*np.cos(angle),
                            sz*(BAR_H/2-edge_radius) + edge_radius*np.sin(angle)))
    def ring(x, y, nx, ny):
        return np.array([(x+u*nx, y+u*ny, BAR_Z+z) for u,z in section])
    def elbow(x, angles):
        return [ring(x+bend_radius*np.cos(a), tangent_y+bend_radius*np.sin(a),
                     np.cos(a), np.sin(a)) for a in angles]

    left = [ring(-post_x,0,-1,0)] + elbow(-tangent_x, np.linspace(np.pi,np.pi/2,13))
    right = elbow(tangent_x, np.linspace(np.pi/2,0,13)) + [ring(post_x,0,1,0)]
    def sweep(rings):
        n = len(section)
        faces = []
        for row in range(len(rings)-1):
            for j in range(n):
                a, b = row*n+j, row*n+(j+1)%n
                faces.extend(((a,b,b+n), (a,b+n,a+n)))
        last = (len(rings)-1)*n
        # End faces are convex; a centre fan avoids collinear boundary triples.
        points = list(np.vstack(rings))
        for idx, contour in ((0,rings[0]),(last,rings[-1])):
            centre = len(points)
            points.append(contour.mean(axis=0))
            for j in range(n):
                faces.append((centre,idx+j,idx+(j+1)%n))
        mesh = trimesh.Trimesh(vertices=points,faces=faces,process=True)
        mesh.fix_normals()
        assert mesh.is_volume
        manifold = md.Manifold(md.Mesh(np.asarray(mesh.vertices,dtype=np.float32),
                                       np.asarray(mesh.faces,dtype=np.uint32)))
        assert manifold.status() == md.Error.NoError
        return manifold

    def mount_cut(side):
        x = side*post_x
        bolt = md.Manifold.cylinder(15.5,2.25,2.25,48).rotate((-90,0,0)).translate((x,-1,BAR_Z))
        # M4 nut enters from the outside near the mounting face. Opposite flats
        # face up/down, so the pocket takes torque as the rear screw is tightened.
        radius = 7.35/np.sqrt(3)
        nut_sweep = [[x+dx+radius*np.cos(a),y,BAR_Z+radius*np.sin(a)]
                     for dx in (0,side*10.) for y in (5.,8.7)
                     for a in np.arange(6)*np.pi/3]
        return bolt + md.Manifold.hull_points(nut_sweep)

    groups = {}
    for name,rings,side in [('left_handle_post',left,-1),('handle',[left[-1],right[0]],0),
                            ('right_handle_post',right,1)]:
        exterior = sweep(rings)
        # The narrow fastener pockets at the mounted feet are filled in the
        # collision envelope. Every exposed bend is represented segment by segment.
        convex = [md.Manifold.hull_points(np.vstack((a,b))) for a,b in zip(rings,rings[1:])]
        groups[name] = (exterior-mount_cut(side) if side else exterior, convex)
    print_body = sweep(left+right) - mount_cut(-1) - mount_cut(1)
    return groups, print_body


def main():
    ASSET.mkdir(exist_ok=True)
    PRINT.mkdir(exist_ok=True)
    robot=ET.Element('robot',name='h3c_high_sided_rounded_drawer')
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
            slug=f'{name}_convex_{index}.obj'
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
    # The back is printed flat on the bed. The roof, both sides and their
    # longitudinal ribs then build upwards together in the printing direction.
    panels=[(-w,w,b,b+1.0,0,192),(-w,w,b,FRONT,191.0,192)]
    panels += [(-w,w,b,b+2.6,z,z+4) for z in (5,94,187)]
    panels += [(x,x+2.4,b,b+2.6,0,192) for x in (-81,-1.2,79)]
    panels += [(x,x+1.8,b,FRONT,187,192) for x in (-76,-.9,74.2)]
    side_solids=[]
    # Taper the inside of the roof's front lip for back-down printing.
    def roof_lip(left,right):
        profile=((FRONT-5,190.8),(FRONT-2,187.8),(FRONT,187.8),
                 (FRONT,191.2),(FRONT-5,191.2))
        return md.Manifold.hull_points([[x,y,z] for x in (left,right) for y,z in profile])
    side_solids.append(roof_lip(-155,155))
    for side in (-1,1):
        def band(a,bb,ys,yt,zs,zt):
            x0,x1=sorted((side*a,side*bb));return (x0,x1,ys,yt,zs,zt)
        panels += [band(154.0,155,b,FRONT,0,192),
                   band(148,155,b,FRONT,0,2.5),
                   band(151,155,b,FRONT,188,192),
                   band(146,155,b,FRONT,95.5,98),
                   band(153,155,b,FRONT,98,114.8),
                   band(147,155,b,FRONT-5,113.5,116),
                   band(142,155,b,FRONT-2,40.5,47.5)]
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
    # Short convex pieces preserve the full lip without PhysX's oblong-hull fallback.
    edges=np.linspace(-155,155,9)
    lips=[roof_lip(left,right) for left,right in zip(edges,edges[1:])]
    link('frame',panels,frame,'01_closed_cabinet_back_down',True,convex=lips+side_solids[1:])
    # Removable physical weight on the lower shelf, omitted from the print plates.
    weight=(-60,60,b+8,b+78,8.2,16.2)
    link('removable_ballast',[weight],box(*weight),material='grip')
    joint('ballast_fixed','frame','removable_ballast',(0,0,0))
    w=TRAY_W/2
    # Fixed, removable front cover. The ballast rests on the frame, not on this cover.
    cover=[(-w,w,-1.0,0,0,87),(-w,w,-2,-.9,0,4),(-w,w,-2,-.9,83,87)]
    for xx in (-147,147):cover += [(xx-4,xx+4,-2,0,36,44)]
    face=solid([box(*a) for a in cover])
    for x in (-147,147):face-=y_bore(x,44-4.35,-4,7,1.7)
    link('lower_drawer',cover,face,'02_lower_front',back_down='front')
    joint('lower_drawer_fixed','frame','lower_drawer',(0,FRONT,4.35))
    # Three continuous walls enclose the moving bin. The captive runners sit
    # outboard of its sides, with 2 mm between each tall wall and its retainer.
    tray=[(-w,w,-1.6,0,0,TRAY_H),
          (-w,w,-TRAY_D,0,0,.8),(-w,w,-5,0,0,3),(-w,w,-145,-143.7,0,14),
          (-w,w,-78,-73,0,2.3),
          (-w,-w+3,-TRAY_D,0,0,14),(w-3,w,-TRAY_D,0,0,14),
          (-2,2,-TRAY_D,0,0,2.3),
          (-71,71,-3.4,-1.2,35,53)]
    inner=BIN_HALF_WIDTH-BIN_WALL
    tray.extend([(-BIN_HALF_WIDTH,-inner,-TRAY_D,0,0,BIN_HEIGHT),
                 (inner,BIN_HALF_WIDTH,-TRAY_D,0,0,BIN_HEIGHT),
                 (-inner,inner,-TRAY_D,-TRAY_D+BIN_WALL,0,BIN_HEIGHT)])
    # Shallow interior lips stiffen the three free top edges.
    tray.extend([(-BIN_HALF_WIDTH,-inner+1,-TRAY_D,0,BIN_HEIGHT-2.2,BIN_HEIGHT),
                 (inner-1,BIN_HALF_WIDTH,-TRAY_D,0,BIN_HEIGHT-2.2,BIN_HEIGHT),
                 (-inner,inner,-TRAY_D,-TRAY_D+BIN_WALL+1,BIN_HEIGHT-2.2,BIN_HEIGHT)])
    for x in (-57,57):tray += [(x-4,x+4,-3.4,-1.2,0,53)]
    raw=solid([box(*a) for a in tray])
    x=BAR_W/2-POST/2
    bores=hole(x)+hole(-x)
    link('door',tray,raw-bores,'03_working_drawer')
    joint('door_joint','frame','door',(0,FRONT,98.35),True)
    groups, handle_body = rounded_handle()
    for name,(visual,convex) in groups.items():
        link(name,[],visual,material='grip',convex=convex)
        joint(name+'_fixed','door',name,(0,0,0))
    export_print(as_mesh(handle_body),'04_rounded_handle')
    ET.indent(robot)
    ET.ElementTree(robot).write(ASSET/'drawer.urdf',encoding='utf-8',xml_declaration=True)
    design=dict(h3c_build_mm=[330,320,325],housing_mm=[WIDTH,DEPTH,HEIGHT],
                assembled_mm=[WIDTH,DEPTH+STANDOFF+BAR_D,HEIGHT],free_span_mm=BAR_W-2*POST,
                straight_grip_mm=90.,section_corner_radius_mm=5.,bend_center_radius_mm=12.,
                moving_bin_side_back_height_mm=BIN_HEIGHT,moving_bin_wall_mm=BIN_WALL,
                tall_wall_to_retainer_mm=147.-BIN_HALF_WIDTH,
                simulation_ballast_kg=.5,ballast_plate_mm=[120,70,8],
                rear_clearance_mm=STANDOFF,bar_section_depth_height_mm=[BAR_D,BAR_H],
                bolt_pitch_mm=2*x,hole_diameter_mm=4.5,handle_query_m=[0,(STANDOFF+BAR_D/2)/1000,BAR_Z/1000],
                side_clearance_mm=round((WIDTH-2*WALL-TRAY_W)/2,2),print_bounds_mm=sizes)
    (ROOT/'dimensions.json').write_text(json.dumps(design,indent=2))
    print(json.dumps(design))


if __name__=='__main__':
    main()
