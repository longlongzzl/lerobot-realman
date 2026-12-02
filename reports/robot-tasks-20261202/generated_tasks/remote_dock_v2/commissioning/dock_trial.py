"""RM75 joint-drive commissioning for an upright TV remote dock."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import sapien
import dock_assets as cad
from dock_ik import Arm, hand_frame
from remote_return import (P, HZ, ARM_NAMES, FINGER_LINKS,FINGER_DRIVES, URDF,ALIASES,load_robot,
                           physics_urdf,rbody,add_box,material,attach_arm_visuals)
from collections import defaultdict

TMP=Path(r'D:\codex_project\机器人\tmp\remote_dock_v2')
YAW=90.
S=np.array([.255,-.048,0.])
D=np.array([.255,.105,0.])
GRIP=.034
BASE=Rotation.from_euler('z',YAW,degrees=True).as_matrix()

class Scene:
    def __init__(self,vis,s,d,yaw):
        self.scene=sapien.Scene() if vis else sapien.Scene([P.PhysxCpuSystem()])
        self.scene.timestep=1/HZ
        self.d=d
        self.drot=BASE
        self.robot_links=set()
        shapes=[v*.001 for v in cad.remote()[1]]
        self.remote,self.body=rbody(self.scene,'remote',shapes,P.PhysxMaterial(.72,.60,0),
            None,True,s+[0,0,.0144])
        if vis:
            from remote_return import visual_hull
            rb=sapien.render.RenderBodyComponent()
            for i,v in enumerate(shapes):
                color=(.10,.13,.16) if i==0 else (.78,.24,.14) if i==1 else (.56,.68,.68)
                visual_hull(rb,v,material(color))
            self.remote.add_component(rb)
        self.remote.pose=sapien.Pose(self.remote.pose.p,Rotation.from_euler('z',yaw,degrees=True).as_quat(scalar_first=True))
        self.body.mass=.083
        self.body.cmass_local_pose=sapien.Pose()
        self.body.inertia=.083/12*np.array([.042**2+.028**2,.138**2+.028**2,.138**2+.042**2])
        self.body.solver_position_iterations=32
        dock,_=rbody(self.scene,'dock',[v*.001 for v in cad.dock()[1]],P.PhysxMaterial(.59,.48,0),
                     material((.11,.40,.37)) if vis else None,center=d)
        dock.pose=sapien.Pose(d,Rotation.from_matrix(BASE).as_quat(scalar_first=True))
        add_box(self.scene,'table',[.27,0,-.026],[.51,.50,.026],color=material((.55,.40,.29)) if vis else None)
        if vis:
            self.scene.set_ambient_light([.55]*3)
            self.scene.add_directional_light([-.4,.5,-1],[1.6,1.55,1.52],shadow=True,shadow_scale=.8)
            self.scene.add_directional_light([.6,-.4,-.7],[.5,.6,.7])

    def read(self):
        forces=defaultdict(lambda:np.zeros(3))
        for c in self.scene.get_contacts():
            a,b=[x.entity.name for x in c.bodies]
            if not c.points: continue
            force=HZ*np.sum([p.impulse for p in c.points],axis=0)
            forces[a,b]+=force; forces[b,a]-=force
        def f(a,b): return np.linalg.norm(forces[a,b])
        p=self.remote.pose.p
        R=Rotation.from_quat(self.remote.pose.q,scalar_first=True).as_matrix()
        tip=p-.069*R[:,0]
        delta=self.drot.T@(tip-self.d)
        fingers=[f(n,'remote') for n in FINGER_LINKS]
        hand=sum(f(n,'remote') for n in self.robot_links)
        table=sum(f(n,'table') for n in self.robot_links if n!='base_link')
        bump=sum(f(n,'dock') for n in self.robot_links)
        v=np.linalg.norm(self.body.linear_velocity); w=np.linalg.norm(self.body.angular_velocity)
        depth=.062-delta[2]
        good=abs(delta[0])<.009 and abs(delta[1])<.012 and depth>.043 and R[2,0]>.94
        supported=f('remote','dock')>.08
        return dict(p=p.tolist(),tip_local_mm=(delta*1000).tolist(),depth_mm=float(depth*1000),
                    upright=float(R[2,0]),speed=float(v),omega=float(w),pair_N=[float(x) for x in fingers],hand_N=hand,bump_N=bump,
                    table_N=table,support_N=f('remote','dock'),object_table_N=f('remote','table'),
                    held=bool(min(fingers)>.05 and bump<.10 and table<.1),
                    lift=bool(min(fingers)>.05 and f('table','remote')<.02 and p[2]>.048),
                    inserted=bool(good),seated=bool(good and supported and hand<.02 and bump<.10 and f('table','remote')<.02 and v<.012 and w<.25))

def trajectory(pad,s,d,grip_z,initial_pitch):
    arm=Arm()
    rng=np.random.default_rng(931)
    seeds=[arm.seed,*rng.uniform(arm.limits[0]*.82,arm.limits[1]*.82,(14,7))]
    offset=np.array([GRIP,0,grip_z-.014])
    def goal(center,angle,rev):
        prop=BASE@Rotation.from_euler('y',angle,degrees=True).as_matrix()
        hand=hand_frame(YAW,angle+initial_pitch,rev)
        return center+prop@offset-hand@pad,hand
    source=s+np.array([0,0,.014])
    seat=d+np.array([0,0,.006+.069+.002])
    top=source+np.array([0,0,.12])
    staging=seat+np.array([0,0,.075])
    ref=[('ready',.8,top,0,0),('approach',1.6,source,0,0),('grasp',.9,source,0,.91),
         ('lift',1.4,top,0,.91),('turn',2.1,staging,-90,.91),('insert',1.6,seat,-90,.91),
         ('release',.85,seat,-90,0),('withdraw',1.2,staging,-90,0),('hold',1.,staging,-90,0)]
    for reverse in (False,True):
        for seed in seeds:
            path=[]; q=seed; failed=False
            for i,(name,time,end,angle,grip) in enumerate(ref):
                _,_,begin,prev_angle,prev_grip=ref[max(0,i-1)]
                points=[]
                for t in np.linspace(0,1,15 if i else 2):
                    k=t*t*(3-2*t)
                    pos,rot=goal(begin*(1-k)+end*k,prev_angle*(1-k)+angle*k,reverse)
                    nq,e,r=arm.solve(pos,rot,q)
                    if e>.0015 or r>.018 or (path and np.max(np.abs(nq-q))>.9):
                        failed=True; break
                    q=nq; points.append(np.r_[q,prev_grip*(1-k)+grip*k])
                if failed: break
                path.append((name,time,np.array(points)))
            if not failed: return path
    raise RuntimeError('Could not connect actuated approach, turn and insertion waypoints')

def trial(args):
    s=S+np.array([args.sx,args.sy,0]); d=D+np.array([args.dx,args.dy,0])
    task=Scene(args.video,s,d,YAW+args.yaw)
    urdf=physics_urdf(URDF,ALIASES,TMP/(args.tag+'.urdf'))
    robot,links,joints=load_robot(task,urdf,args.force)
    robot.set_qpos(robot.qpos.copy())
    for _ in range(3): task.scene.step()
    tcp=links['gripper_tcp'].entity.pose.inv()
    pad=np.mean([(tcp*links[n+'_pad'].entity.pose).p for n in ('left','right')],axis=0)
    print('pad',pad,flush=True)
    if getattr(args,'home',False):
        from home_motion import reference,ROOT
        robot.set_root_pose(sapien.Pose([0,0,0],Rotation.from_matrix(ROOT).as_quat(scalar_first=True)))
        path=reference(pad,s,d+[args.miss,0,0],args.z,args.pitch,YAW+args.yaw,args.grip_offset)
    else:
        path=trajectory(pad,s,d+[args.miss,0,0],args.z,args.pitch)
    names=[j.name for j in robot.active_joints]; q=robot.qpos.copy()
    q[[names.index(n) for n in ARM_NAMES]]=path[0][2][0,:7]
    robot.set_qpos(q); robot.set_qvel(np.zeros_like(q))
    if args.video:
        from render_remote_demo import Record,PHASES,view
        PHASES['insert']='插入高底座'
        attach_arm_visuals(links)
        rec=Record(task.scene,TMP/(args.tag+'.mp4'),d[:2],s[:2])
        rec.closeup=view(task.scene,'settled_dock',d+[.23,-.25,.20],d+[0,0,.070],.54)
    seq={}; events={}; k=0; stable=0; longest=0; trace=[]
    for name,seconds,points in path:
        rows=[]; n=int(round(seconds*HZ))
        for i in range(n):
            if i%20==0:
                ratio=min(1.,(i+20)/n)*(len(points)-1)
                a=int(ratio); t=ratio-a
                cmd=(1-t)*points[a]+t*points[min(a+1,len(points)-1)]
                for j,v in zip(ARM_NAMES,cmd): joints[j].set_drive_target(float(v))
                g=cmd[-1]
                if args.mode=='empty' or (args.mode=='drop' and name in ('turn','insert','release')): g=0.
                if args.mode=='hold' and name in ('release','withdraw','hold'): g=.91
                for j in FINGER_DRIVES: joints[j].set_drive_target(float(g))
            task.scene.step(); k+=1
            if args.video and k%16==0: rec.frame(name,k/HZ)
            if k%20: continue
            r=task.read()
            r['stage']=name; r['t']=k/HZ
            r['object_q']=task.remote.pose.q.tolist()
            r['pads']=[links[n+'_pad'].entity.pose.p.tolist() for n in ('left','right')]
            r['q7']=robot.qpos[[names.index(n) for n in ARM_NAMES]].tolist()
            r['drive']=np.r_[cmd[:7],g].tolist()
            for flag in ('held','lift','inserted','seated'):
                if r[flag] and flag not in events: events[flag]=k/HZ
            stable=stable+1 if r['seated'] else 0; longest=max(longest,stable)
            rows.append(r);trace.append(r)
        seq[name]=rows[-1]
        print(name, 'pos',np.round(rows[-1]['p'],3),'pair',np.round(rows[-1]['pair_N'],2),
              'tip',np.round(rows[-1]['tip_local_mm'],1),'table',round(rows[-1]['table_N'],1),
              'arm_err',round(float(np.max(np.abs(robot.qpos[[names.index(n) for n in ARM_NAMES]]-points[-1,:7]))),3),flush=True)
    if args.video: rec.close()
    ordered=all(k in events for k in ('held','lift','inserted','seated')) and list(events)==['held','lift','inserted','seated']
    success=bool(ordered and stable>=10)
    (TMP/(args.tag+'.json')).write_text(json.dumps(dict(success=success,events_s=events,stable_s=stable/20,
        options=vars(args),phases=seq,trace=trace),indent=1))
    print('RESULT', success, events,stable/20)
    return success
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='trial1')
    p.add_argument('--mode',choices=['normal','hold','empty','drop'],default='normal')
    for name,value in dict(z=.026,force=1.8,pitch=12.,sx=0.,sy=0.,dx=0.,dy=0.,yaw=0.,miss=0.).items():
        p.add_argument('--'+name,type=float,default=value)
    p.add_argument('--video',action='store_true')
    p.add_argument('--home',action='store_true')
    p.add_argument('--grip-offset',type=float,default=.034)
    raise SystemExit(0 if trial(p.parse_args()) else 2)
