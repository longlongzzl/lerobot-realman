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
            light=.78+.22*max(0,n@unit([-.5,1,2]))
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
label(48,29,'薄壁抽屉柜与大把手',36,True)
label(49,90,'完整柜顶、背板与侧板   /   毫米',19)
ImageDraw.Draw(base).line((49*S,143*S,1271*S,143*S),fill='#c4ceca',width=2*S)
draw_part(closed+[(n,[0,111,98.35],dark) for n in handle],(50,166,697,385),[-.70,1.52,.64])
rear=[('frame',[0,0,0],[219,217,207]),('lower_drawer',[0,85,4.35],[204,210,202]),('door',[0,85,98.35],[216,222,213])]
draw_part(rear+[(n,[0,85,98.35],dark) for n in handle],(785,212,443,270),[.76,-1.6,.73])
label(61,561,'柜体  310 × 150 × 192',24,True)
label(61,609,'把手宽 128 mm   ·   净跨 100 mm   ·   背后净空 34 mm',17)
label(804,561,'背面与柜顶',24,True)
label(804,609,'外壳一体打印，内侧加强筋',17)
base.resize((W,H),Image.Resampling.LANCZOS).save(r/'drawer_preview.png')
