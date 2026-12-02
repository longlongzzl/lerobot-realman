"""Bounded RM75 inverse kinematics using the robot's URDF joint axes."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from remote_return import ArmKinematics, URDF


class Arm(ArmKinematics):
    def __init__(self):
        super().__init__(URDF)
        self.seed = np.array([-.25,.45,0.,-1.45,0.,-1.1,0.])

    def solve(self, pos, rot, seed):
        previous = np.clip(seed, *self.limits)
        def calc(q):
            T = np.eye(4)
            axes, pivots = [], []
            for origin, i, axis in self.chain:
                T = T @ origin
                if i is not None:
                    axes.append(T[:3,:3]@axis)
                    pivots.append(T[:3,3].copy())
                    T[:3,:3] = T[:3,:3] @ Rotation.from_rotvec(q[i]*axis).as_matrix()
            axes = np.array(axes)
            delta = Rotation.from_matrix(T[:3,:3] @ rot.T).as_rotvec()
            theta = np.linalg.norm(delta)
            x,y,z = delta
            skew = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
            factor = (1-theta/2 / np.tan(theta/2))/theta**2 if theta>.0001 else 1/12
            jac = np.vstack([np.cross(axes, T[:3,3]-pivots).T,
                             .16*(np.eye(3)-skew/2+factor*(skew@skew))@axes.T,
                             .0005*np.eye(7)])
            return np.r_[T[:3,3]-pos, .16*delta, .0005*(q-previous)],jac
        cache = {}
        def part(q,i):
            if 'q' not in cache or not np.array_equal(q,cache['q']):
                cache.update(q=q.copy(),value=calc(q))
            return cache['value'][i]
        res = least_squares(lambda q: part(q,0),previous,jac=lambda q:part(q,1),bounds=tuple(self.limits),
                            max_nfev=90,gtol=2e-8)
        err=part(res.x,0)
        return res.x,np.linalg.norm(err[:3]),np.linalg.norm(err[3:6])/.16

def hand_frame(yaw, pitch, reverse=False):
    return Rotation.from_euler('z',yaw,degrees=True).as_matrix() @ Rotation.from_euler('y',pitch,degrees=True).as_matrix() @ Rotation.from_euler('ZX',[180 if reverse else 0,180],degrees=True).as_matrix()

if __name__=='__main__':
    arm=Arm()
    rng=np.random.default_rng(841)
    seeds=[arm.seed,np.array([-.58,1.12,-1.46,-1.5,-1.12,-1.70,-1.12]),*rng.uniform(arm.limits[0]*.85,arm.limits[1]*.85,(4,7))]
    for yaw in (90,0):
        for deg in (0,25,-40,-65,-85):
            for x,y in ((.34,-.08),(.34,.08),(.43,.06)):
                endpoint=[x,y,.025 if deg in (0,25) else .16]
                vals=[]
                for s in seeds:
                    q,e,r=arm.solve(endpoint,hand_frame(yaw,deg),s)
                    vals.append(e*1000+r*50)
                    if vals[-1]<.3: break
                print(yaw,deg,x,y,round(min(vals),2),flush=True)
