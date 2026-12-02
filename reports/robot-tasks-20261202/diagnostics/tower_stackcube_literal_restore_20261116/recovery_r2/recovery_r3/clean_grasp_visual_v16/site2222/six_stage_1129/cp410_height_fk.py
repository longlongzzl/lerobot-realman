from pathlib import Path
import hashlib,json,xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation as Rot
root=Path('D:/codex_project/机器人')
urdf=root/'tmp/pusht_pair_migrate22/ms_assets/data/robots/RM75_gripper/RM75-B/urdf/RM75-B.urdf'
def fk(q,urdf=urdf):
    joints=ET.fromstring(urdf.read_bytes()).findall('joint')
    transforms={'base_link':(Rot.from_euler('z',90,degrees=True),np.zeros(3))}
    pending=list(joints)
    while pending:
        next_set=[]
        for j in pending:
            parent=j.find('parent').get('link')
            if parent not in transforms:next_set.append(j);continue
            child=j.find('child').get('link')
            ori=j.find('origin')
            xyz=np.fromstring(ori.get('xyz'),sep=' ');rpy=np.fromstring(ori.get('rpy'),sep=' ')
            rot,tr=transforms[parent]
            local=Rot.from_euler('xyz',rpy)
            if j.get('type')=='revolute':
                angle=q[int(j.get('name').split('_')[1])-1] if j.get('name').startswith('joint_') else q[7]
                local=local*Rot.from_rotvec(np.fromstring(j.find('axis').get('xyz'),sep=' ')*angle)
            transforms[child]=(rot*local,tr+rot.apply(xyz))
        assert len(next_set)<len(pending);pending=next_set
    lr=[transforms['gripper_'+s+'_Support_Link'] for s in ['Left','Right']]
    pad=[]
    for side,(rr,t) in enumerate(lr):
        other=lr[1-side][1]
        inward=rr.inv().apply(other-t)[0]>0
        pad.append(t+rr.apply([-.017 if inward else -.0255,.051,0]))
    return np.array(pad),transforms['gripper_tcp'][1]
if __name__=='__main__':
    a=json.loads((root/'diagnostics/stack_deploy_20261031/read_cp410_joint_record22_22.json').read_bytes())['data']
    x=np.stack([fk(row)[0].mean(0) for row in a['q']]);tcp=np.stack([fk(row)[1] for row in a['q']])
    print(json.dumps(dict(nominal_pad_mm=(x[::10]*1000).round(1).tolist(),min_z_mm=float(x[:,2].min()*1000),median_last_50=float(np.median(x[-50:,2])*1000),max_z_mm=float(x[:,2].max()*1000),
                    tcp_last50=float(np.median(tcp[-50:,2])*1000),q_range=np.percentile(np.array(a['q'])[:,7],[0,50,100]).tolist())))

