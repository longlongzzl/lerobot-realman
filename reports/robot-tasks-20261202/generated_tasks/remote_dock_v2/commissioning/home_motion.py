"""Joint-space rollout reference for diagnosing full-home, variable-yaw starts."""
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from dock_ik import Arm,hand_frame

HOME=np.deg2rad([90,0,0,-90,0,-90,60])
ROOT=Rotation.from_euler('z',90,degrees=True).as_matrix()

def reference(pad,src,dst,z,tilt,yaw,grip_offset=.034):
    for candidate in dict.fromkeys((tilt,0,-12)):
        path=_solve(pad,src,dst,z,candidate,yaw,grip_offset)
        if path is not None:
            return path
    raise RuntimeError('No continuous full-home IK branch for this reference motion')

def _solve(pad,src,dst,z,tilt,yaw,grip_offset):
    arm=Arm(); h=arm.fk(HOME)
    home_r=ROOT@h[:3,:3];home_p=ROOT@h[:3,3]+home_r@pad
    offset=np.array([grip_offset,0,z-.014])
    zrot=lambda angle:Rotation.from_euler('z',angle,degrees=True).as_matrix()
    obj=zrot(yaw)
    p=src+[0,0,.014]+obj@offset
    def solve_step(p,r,q):
        return arm.solve(ROOT.T@(p-r@pad),ROOT.T@r,q)
    dock_yaws=sorted([90,-90],key=lambda v:abs((v-yaw+180)%360-180))
    for reverse in (False,True):
        for dock_yaw in dock_yaws:
            grasp_r=hand_frame(yaw,tilt,reverse)
            final_r=hand_frame(dock_yaw,-90+tilt,reverse)
            final_obj=zrot(dock_yaw)@Rotation.from_euler('y',-90,degrees=True).as_matrix()
            at_seat=dst+[0,0,.077]+final_obj@offset
            stages=[('ready',.25,home_p,home_r,0),('approach',1.55,p+[0,0,.10],grasp_r,0),
                    ('approach',1.2,p,grasp_r,0),('grasp',.85,p,grasp_r,.91),
                    ('lift',1.15,p+[0,0,.135],grasp_r,.91),('turn',2.7,at_seat+[0,0,.085],final_r,.91),
                    ('insert',1.8,at_seat,final_r,.91),('release',.8,at_seat,final_r,0),
                    ('withdraw',1.4,at_seat+[0,0,.085],final_r,0),('hold',1.,at_seat+[0,0,.085],final_r,0)]
            q=HOME.copy();path=[];last=(home_p,home_r,0)
            for name,duration,end,end_r,g in stages:
                samples=[]
                begin,begin_r,g0=last
                rots=Slerp([0,1],Rotation.from_matrix([begin_r,end_r]))
                for t in np.linspace(0,1,23):
                    b=t*t*(3-2*t)
                    r=rots(b).as_matrix()
                    target=(1-b)*begin+b*end
                    v,e,a=solve_step(target,r,q)
                    if e>.0015 or a>.018 or np.max(np.abs(v-q))>.85:break
                    q=v;samples.append(np.r_[q,(1-b)*g0+b*g])
                else:
                    path.append((name,duration,np.array(samples)));last=(end,end_r,g)
                    continue
                break
            else:return path
    return None
