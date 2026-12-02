import numpy as np,hashlib
from pathlib import Path
base=Path('D:/codex_project/机器人/tmp/v127_gripper_assets/meshes')
for side in ('Left','Right'):
    b=(base/(side+'_Support_Link.STL')).read_bytes()
    data=np.frombuffer(b[84:],dtype=np.dtype([('normal','<f4',(3,)),('points','<f4',(3,3)),('attr','<u2')]))
    t=data['points'].astype(float)*1000
    v=t.reshape(-1,3)
    ar=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2
    print(side,hashlib.sha256(b).hexdigest(),np.round([v.min(0),v.max(0)],1))
    for i in np.argsort(ar)[-16:][::-1]:
        print(round(ar[i]),np.round(t[i].min(0),1),np.round(t[i].max(0),1),np.round(data['normal'][i],1))

