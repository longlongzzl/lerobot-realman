from pathlib import Path
import numpy as np
import trimesh
from PIL import Image,ImageDraw,ImageFont,ImageFilter
import cv2
r=Path(__file__).resolve().parent
asset=r/'drawer_asset'
W,H,S=1320,660,2
base=Image.new('RGB',(W*S,H*S),(248,247,244))
def font(size,bold=False):return ImageFont.truetype('C:/Windows/Fonts/'+('msyhbd.ttc' if bold else 'msyh.ttc'),size*S)
def label(x,y,t,size=20,bold=False,color='#293e40'):
    ImageDraw.Draw(base).text((x*S,y*S),t,font=font(size,bold),fill=color)
def unit(a):
    a=np.asarray(a);return a/np.linalg.norm(a)
def draw_part(names,box,view):
    x,y,w,h=box
    cam=unit(view);right=unit(np.cross([0,0,1],cam));up=unit(np.cross(cam,right))
    all_tri=[];projected=[]
    for name,shift,color in names:
        m=trimesh.load_mesh(asset/(name+'.stl'))
        tri=m.triangles*1000+shift
        proj=tri@np.array([right,-up,cam]).T
        projected.append(proj.reshape(-1,3))
        for vs,n in zip(proj,m.face_normals):
            if n@cam<=1e-6:continue
            light=.62+.38*max(0,n@unit([-.5,1,2]))
            all_tri.append((vs,(np.array(color)*light).astype(np.uint8)))
    pts=np.concatenate(projected)
    lo,hi=pts[:,:2].min(0),pts[:,:2].max(0)
    scale=.96*min(w/(hi[0]-lo[0]),h/(hi[1]-lo[1]))*S
    origin=(np.array([x+w/2,y+h/2])*S)-(lo+hi)/2*scale
    img=np.array(base);depth=np.full(img.shape[:2],-np.inf,dtype=np.float32)
    for vs,color in all_tri:
        px=vs[:,:2]*scale+origin
        xa,ya=np.floor(px.min(0)).astype(int);xb,yb=np.ceil(px.max(0)).astype(int)
        xx,yy=np.meshgrid(np.arange(xa,xb+1)+.5,np.arange(ya,yb+1)+.5)
        a,b,c=px
        den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-5:continue
        u=((b[1]-c[1])*(xx-c[0])+(c[0]-b[0])*(yy-c[1]))/den
        v=((c[1]-a[1])*(xx-c[0])+(a[0]-c[0])*(yy-c[1]))/den
        zz=u*vs[0,2]+v*vs[1,2]+(1-u-v)*vs[2,2]
        d=depth[ya:yb+1,xa:xb+1];mask=(u>=-1e-6)&(v>=-1e-6)&(u+v<=1.000001)&(zz>d)
        d[mask]=zz[mask];img[ya:yb+1,xa:xb+1][mask]=color
    base.paste(Image.fromarray(img))
closed=[('frame',[0,0,0],[219,217,207]),('lower_drawer',[0,85,4.35],[204,210,202]),
        ('door',[0,111,98.35],[216,222,213])]
handle=['handle','left_handle_post','right_handle_post']
dark=[55,73,76]
label(48,29,'高边抽屉与圆角把手',36,True)
label(49,90,'活动抽屉与柜体装配   /   毫米',19)
ImageDraw.Draw(base).line((49*S,143*S,1271*S,143*S),fill='#c4ceca',width=2*S)
full=[('frame',[0,0,0],[219,217,207]),('lower_drawer',[0,85,4.35],[204,210,202]),
      ('door',[0,156,98.35],[204,215,199])]
draw_part(full+[(n,[0,156,98.35],dark) for n in handle],(45,172,608,355),[-.80,1.1,.92])
loose=[('door',[0,0,0],[207,217,201])]+[(n,[0,0,0],dark) for n in handle]
draw_part(loose,(689,185,575,316),[-.57,-1.16,1.14])
label(54,550,'装配后拉开 71 mm',24,True)
label(54,599,'柜体 310 × 150 × 192 mm，顶板与背板封闭',17)
label(702,550,'活动抽屉单独取出',24,True)
label(702,599,'两块侧板与整块后板均高 80 mm，板厚 1.4 mm',17)
base.resize((W,H),Image.Resampling.LANCZOS).save(r/'drawer_preview.png')
W,H=820,440
base=Image.new('RGB',(W*S,H*S),(248,247,244))
label(37,17,'圆角把手',30,True)
draw_part([(n,[0,0,0],dark) for n in handle],(65,82,680,239),[-.36,1.05,1.25])
label(45,337,'握持直段 90 mm   ·   背后净空 34 mm',20,True)
label(46,386,'横杆截面 14 × 16 mm，截面圆角 R5，弯头中心线半径 12 mm',16)
base.resize((W,H),Image.Resampling.LANCZOS).save(r/'rounded_handle.png')
