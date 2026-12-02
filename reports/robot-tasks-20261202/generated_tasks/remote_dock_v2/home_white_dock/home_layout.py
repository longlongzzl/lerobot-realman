"""Home reset, calibrated image footprint and a fixed tabletop dock."""
from itertools import product
import numpy as np
import torch
from camera_contract import EYE,FOV,nominal_k,world_to_cv

XY_LOW=(.163,-.075)
XY_HIGH=(.248,.008)
DOCK_XY=(.255,.105)
DOCK_YAW=np.pi/2

def image_planes():
    k=nominal_k(FOV-np.deg2rad(2))
    image=np.stack((k[0]-2*k[2],125*k[2]-k[0],k[1]-2*k[2],125*k[2]-k[1]))
    return np.concatenate([image@world_to_cv(EYE+off) for off in product((-.0125,.0125),repeat=3)])

def margins(xy,yaw,scale,dock_scale,planes):
    # Minimum signed plane value over the eight extreme vertices of the rotated box.
    cs,sn=torch.cos(yaw),torch.sin(yaw)
    px,py,pz,bias=planes.T
    mid=xy@planes[:,:2].T+(.014*scale[...,None]+.00035)*pz+bias
    half=scale[...,None]*(.069*(cs[...,None]*px+sn[...,None]*py).abs()+
                         .021*(-sn[...,None]*px+cs[...,None]*py).abs()+.0152*pz.abs())
    image_gap=(mid-half).amin(-1)
    extent_y=scale*(.069*sn.abs()+.021*cs.abs())
    dock_gap=DOCK_XY[1]-.041*dock_scale-xy[...,1]-extent_y
    return image_gap,dock_gap

def sample_source(scale,dock_scale):
    device=scale.device
    n=len(scale)
    yaw=(torch.rand(n,device=device)*2-1)*np.pi
    lo=scale.new_tensor(XY_LOW);hi=scale.new_tensor(XY_HIGH)
    xy=lo+(hi-lo)*torch.rand((n,32,2),device=device)
    planes=scale.new_tensor(image_planes())
    # A certified fallback keeps even rare rejection batches inside the same workspace.
    xy[:,-1]=scale.new_tensor([.174,-.042])
    gap,space=margins(xy,yaw[:,None],scale[:,None],dock_scale[:,None],planes)
    ok=(gap>=0)&(space>=.006)
    idx=ok.long().argmax(1)
    return xy[torch.arange(n,device=device),idx],yaw
