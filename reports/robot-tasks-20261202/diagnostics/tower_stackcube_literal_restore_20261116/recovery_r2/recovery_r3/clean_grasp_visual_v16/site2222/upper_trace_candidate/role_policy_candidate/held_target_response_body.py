from mani_skill.utils.structs.pose import Pose
from actor_target_roles import target_role_pixels


def rng_state():
    return random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all()


def restore(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    torch.cuda.set_rng_state_all(state[3])


def rollout(env,net,seed,sign):
    torch.manual_seed(seed)
    obs,info=env.reset(seed=seed,options={'reconfigure':True})
    u=env.unwrapped
    info=annotate(u,info)
    red,blue,green=u.physical_a,u.physical_b,u.cube_c
    dev=u.device
    assert (obs['state'][:,:7]-obs['state'][:,8:15]).abs().max()<.01 and not obs['state'][:,22].any()
    head=net.feature_net.extractors['rgb_0'].roi_predictor
    arm=u.agent.tcp
    active=torch.ones(32,dtype=torch.bool,device=dev)
    fork=torch.zeros(32,dtype=torch.long,device=dev)
    streak=torch.zeros_like(fork)
    poses=lambda:torch.cat([o.pose.raw_pose for o in (red,blue,green,arm)],dim=1)
    initial=poses().clone()
    start_rgb=[hashlib.sha256(x.tobytes()).hexdigest() for x in obs['rgb_0'].cpu().numpy()]
    records={}
    trace=[]
    previous_supported=torch.zeros_like(active)
    with torch.no_grad():
        for t in range(1,301):
            rgb=obs['rgb_0']
            action=net.get_action({'state':obs['state'],'rgb_0':rgb},info['full_private_state'],deterministic=True,alpha=0.)
            post=(fork>0)&(fork==t-1)
            if post.any():
                ids=torch.where(post)[0]
                image=target_role_pixels(rgb[ids],head.last_pred_bboxes_float[ids],head.last_vis[ids])
                head(image.permute(0,3,1,2).float()/255.)
                vis=head.last_vis[:,2]
                box=head.last_pred_bboxes_float[:,2]/vis.clamp_min(.05)[:,None]
                centers=(box[:,:2]+box[:,2:])*.5
                for j,i in enumerate(ids.tolist()):
                    records[i].update(image_after=hashlib.sha256(rgb[i].cpu().numpy().tobytes()).hexdigest(),
                                      support_yx=centers[j].tolist(),support_visibility=float(vis[j]))
            can=active&(fork==0)&(streak>=10)&(t<=264)&previous_supported
            if can.any():
                delta=green.pose.p[:,:2]-red.pose.p[:,:2]
                distance=delta.norm(dim=1)
                axis=torch.stack([-delta[:,1],delta[:,0]],dim=1)/distance.clamp_min(.001)[:,None]
                permitted=can&(distance>.07)&(red.linear_velocity.norm(dim=1)<.02)&(blue.linear_velocity.norm(dim=1)<.02)
                for sign_check in (-1,1):
                    for body in (red,blue):
                        proposed=body.pose.p[:,:2]+sign_check*.03*axis
                        permitted &= (proposed[:,0]>.145)&(proposed[:,0]<.355)&(proposed[:,1]>-.055)&(proposed[:,1]<.155)
                        permitted &= ((arm.pose.p[:,:2]-proposed).norm(dim=1)>.075)|(arm.pose.p[:,2]>.15)
                        permitted &= (green.pose.p[:,:2]-proposed).norm(dim=1)>.067
                if permitted.any():
                    ids=torch.where(permitted)[0]
                    physical=poses()
                    for i in ids.tolist():
                        records[i]=dict(t=t,axis=axis[i].tolist(),state=obs['state'][i].tolist(),poses=physical[i].tolist(),
                            action=action[i].tolist(),image=hashlib.sha256(rgb[i].cpu().numpy().tobytes()).hexdigest())
                    for body in (red,blue):
                        goal=body.pose.p.clone()
                        goal[ids,:2]+=sign*.03*axis[ids]
                        body.set_pose(Pose.create_from_pq(p=goal,q=body.pose.q.clone()))
                    u.scene.px.gpu_apply_rigid_dynamic_data()
                    fork[ids]=t
            obs,_,terminated,truncated,info=env.step(action)
            info=annotate(u,info)
            table=u._compute_contact_mask(u.gripper_links,u.table_scene.table)
            grip=u.agent.is_grasping(green)&~table
            supported=info['phase_current']&(u.scene.get_pairwise_contact_forces(red,blue).norm(dim=1)>.05)
            high=grip&(bottom_clearance(green.pose,.015)>.04)&supported&(obs['state'][:,22]>.5)
            streak=torch.where(active&high,streak+1,0)
            fingers=(u._compute_contact_mask(u.gripper_links,red)|u._compute_contact_mask(u.gripper_links,blue))
            upper_load=u.scene.get_pairwise_contact_forces(green,red).norm(dim=1)>.05
            session=torch.cat([active[:,None],grip[:,None],supported[:,None],fingers[:,None],upper_load[:,None],
                red.pose.p,blue.pose.p,green.pose.p,arm.pose.p,action],dim=1)
            trace.append(session.cpu().numpy().copy())
            previous_supported=supported
            active&=~(terminated.bool()|truncated.bool())
    path=art/('target_%d_%+d.npz'%(seed,sign))
    np.savez_compressed(path,values=np.stack(trace),start=initial.cpu().numpy())
    return dict(seed=seed,sign=sign,episodes=32,records=records,initial_rgb=start_rgb,trace=path.name,
                sha=hashlib.sha256(path.read_bytes()).hexdigest())


env=make_env()
try:
    obs,_=env.reset(seed=1)
    net=load_model_source().Agent('softmax',.2,env,{k:obs[k] for k in ('state','rgb_0')},'4',10,5,
        env.unwrapped.device,0,30,1,1,critic_use_pi=1,roi_keys=('gripper','cube_a','cube_b','cube_c')).to(env.unwrapped.device)
    weight=Path(spec['checkpoint'])
    assert hashlib.sha256(weight.read_bytes()).hexdigest()==spec['weights_sha256']
    cp=torch.load(weight,map_location='cpu',weights_only=False)
    net.load_state_dict(cp['agent'],strict=True)
    net.eval()
    assert net.uses_release_history and tensor_digest(net.state_dict())==spec['model_digest']
    restore((cp['rng_python'],cp['rng_numpy'],cp['rng_torch'],cp['rng_cuda']))
    del cp
    report=dict(model=spec['model_digest'],training_steps=0,optimizer_steps=0,scenes=[])
    for seed in spec['seeds']:
        same=rng_state()
        for sign in (-1,1):
            restore(same)
            report['scenes'].append(rollout(env,net,seed,sign))
            tmp=art/'REPORT.pending'
            tmp.write_text(json.dumps(report,allow_nan=False))
            tmp.replace(art/'REPORT.json')
    assert tensor_digest(net.state_dict())==spec['model_digest'] and sum(s['episodes'] for s in report['scenes'])==256
finally:
    env.close()
    torch.cuda.synchronize()
(art/'TEARDOWN_READY.json').write_text(json.dumps(dict(done=True)))
os._exit(0)
