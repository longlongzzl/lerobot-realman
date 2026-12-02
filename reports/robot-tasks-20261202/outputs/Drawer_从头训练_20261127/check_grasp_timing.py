"""Validate the timing reward on recorded grasps, approach apertures and misplaced jaws."""
import json
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import sapien
import torch

from grasp_timing import approach_progress, closing_readiness, premature_close_cost, retreat_adjustment


here = Path(__file__).resolve().parent
project = here.parents[1]
source = project / 'tmp/drawer_grasp_restore_20261114/p24_zz_source_readonly'
sys.path.insert(0, str(source))
from retreat_kinematics import pose


def check_recorded_geometry():
    bank = np.load(source / 'bank_validated.npz')
    valid = json.loads((source / 'BANK_QUALIFIED.json').read_text())['qualified_indices']
    tree = ET.parse(project / 'diagnostics/drawer_true_withdraw_20261113_r1/RM75-B.urdf')
    # SAPIEN supplies its native joint ordering. Mesh assets are unnecessary for FK.
    for link in tree.getroot().findall('link'):
        for shape in link.findall('visual') + link.findall('collision'):
            link.remove(shape)
    drawer = ET.parse(source / 'drawer_asset/drawer.urdf').getroot()
    slide = drawer.find("joint[@name='door_joint']")
    origin = np.fromstring(slide.find('origin').get('xyz'), sep=' ')
    axis = np.fromstring(slide.find('axis').get('xyz'), sep=' ')
    bar = drawer.find("link[@name='handle']/collision/origin")
    center = np.fromstring(bar.get('xyz'), sep=' ')
    assert np.allclose(axis,[0,1,0]) and np.allclose(center,[0,.0275,.02485])
    groups, distances, geometry = [], [], []
    with tempfile.TemporaryDirectory(dir=project/'tmp') as temp:
        urdf = Path(temp)/'hand.urdf'
        tree.write(urdf)
        scene = sapien.Scene(systems=[sapien.physx.PhysxCpuSystem()])
        loader = scene.create_urdf_loader()
        loader.fix_root_link = True
        robot = loader.load(str(urdf))
        links = {link.name:link for link in robot.links}
        for i in valid:
            group = bank['group'][i]
            if group not in (1, 2, 3):
                continue
            base = bank['robot_pose'][i]
            robot.set_root_pose(sapien.Pose(base[:3],base[3:]))
            robot.set_qpos(bank['robot_qpos'][i])
            door = pose(bank['door_pose'][i])
            target = (door @ np.r_[origin + axis*bank['door_qpos'][i,0] + center,1])[:3]
            left,right,wrist = (links[k].entity_pose.p.copy() for k in ('left_pad','right_pad','gripper_base_link'))
            geometry.append([left, right, target, door[:3,0], wrist])
            groups.append(group)
            distances.append(np.linalg.norm((left+right)/2-target))
    data = torch.tensor(np.asarray(geometry),dtype=torch.float64)
    ready = closing_readiness(*data.unbind(dim=1)).numpy()
    g,d = np.array(groups),np.array(distances)
    print('settled bank: group, count, median distance mm, full readiness, median readiness')
    for k in (1,2,3):
        ix = g==k
        print(k,int(ix.sum()),round(1000*np.median(d[ix]),2),int((ready[ix]>.999).sum()), round(float(np.median(ready[ix])),3))
    far = (g==3)&(d>.04)
    assert far.any() and np.max(ready[far])==0
    assert np.isfinite(ready).all()
    assert np.median(ready[g==1])>.9 and np.median(ready[g==2])>.9


def check_phases():
    axis = torch.tensor([1.,0.,0.])
    center = torch.zeros(3)
    jaw = torch.tensor([0.,0.,.0175])
    wrist=torch.tensor([0.,-.21,0.])
    direct = closing_readiness(jaw,-jaw,center,axis,wrist)
    # Behind the tips is inside the hand. In front of the tips is still outside.
    assert closing_readiness(jaw,-jaw,torch.tensor([0.,-.020,0.]),axis,wrist)==1
    assert closing_readiness(jaw,-jaw,torch.tensor([0.,.020,0.]),axis,wrist)==0
    assert direct.item()==1.
    for shift in ([0,.045,0],[.0272,0,0],[0,0,.03]):
        off = torch.tensor(shift)
        assert closing_readiness(off+jaw,off-jaw,center,axis,wrist+off)==0.
    assert closing_readiness(.0175*axis,-.0175*axis,center,axis,wrist)==0.
    gap = torch.tensor(.035)
    ready = torch.tensor(0.)
    for drive in (.0,.69,.73):
        assert premature_close_cost(ready,torch.tensor(drive/.455-1),gap)==0.
    assert premature_close_cost(ready,torch.tensor(1.),gap)>.099
    assert premature_close_cost(ready,torch.tensor(1.),torch.tensor(.017))>.15
    assert premature_close_cost(direct,torch.tensor(1.),torch.tensor(.017))==0.
    # This trace recorded aperture, not pad poses. Check the physical-gap part alone.
    trace=json.loads((here/'drawer_fresh_geometry_20261127_r1/script_3.json').read_text())
    approach=torch.tensor([r['gap'] for r in trace if r['phase']=='approach'])
    assert (premature_close_cost(ready,torch.tensor(.69/.455-1),approach)==0).all()
    assert min(r['gap'] for r in trace if r['phase']=='set_aperture')>=.03
    print('successful reference: approach steps and min/max gap mm',len(approach),
          round(float(approach.min()*1000),2),round(float(approach.max()*1000),2))


def check_approach_credit():
    best=torch.tensor([.10,.10])
    active=torch.tensor([True,False])
    for distance, expected in ((.08,.30),(.05,.60),(.05,0.),(.08,0.),(.05,0.),(.04,.30)):
        best,credit=approach_progress(best,torch.full_like(best,distance),active)
        torch.testing.assert_close(credit,torch.tensor([expected,0.]))
    torch.testing.assert_close(best,torch.tensor([.04,.10]))


def check_retreat():
    best=torch.tensor(.08)
    previous=best
    adjustments=[]
    for value in (.08,.09,.115,.50,.50,.115,.09,.08,.06):
        distance=torch.tensor(value)
        r=retreat_adjustment(best,previous,distance,torch.tensor(True))
        assert retreat_adjustment(best,previous,distance,torch.tensor(False))==0
        adjustments.append(r)
        best,_=approach_progress(best,distance,torch.tensor(True))
        previous=distance
    result=torch.stack(adjustments)
    torch.testing.assert_close(result,torch.tensor([0.,0.,-.16,-3.08,0.,3.08,.16,0.,0.]))
    assert abs(result.sum())<1e-5


if __name__=='__main__':
    check_approach_credit()
    check_retreat()
    check_phases()
    check_recorded_geometry()

