import pytorch_kinematics as pk


class VerticalCorrection:
    def __init__(self,u):
        self.u=u
        self.chain=pk.build_serial_chain_from_urdf(Path(u.agent.urdf_path).read_bytes(),'gripper_tcp').to(device=u.device)
        assert self.chain.get_joint_parameter_names()==list(u.agent.arm_joint_names)
        self.base=u.agent.robot.pose.to_transformation_matrix()
        test=self.base@self.chain.forward_kinematics(u.agent.robot.get_qpos()[:,:7]).get_matrix()
        assert torch.allclose(test,u.agent.tcp.pose.to_transformation_matrix(),atol=1e-4,rtol=0)
        self.limits=u.agent.robot.get_qlimits()[0,:7]
        self.eye=torch.eye(6,device=u.device)

    def calculate(self,action,target,gate,gap):
        result=action.clone()
        metrics=torch.zeros((len(gate),3),device=action.device)
        if not gate.any():return result,metrics
        ids=torch.where(gate)[0]
        origin=target[ids]
        old=action[ids,:7].clamp(-1,1)
        planned=origin+.05*old
        within=((planned>=self.limits[:,0])&(planned<=self.limits[:,1])).all(dim=1)
        base=self.base[ids]
        pose=base@self.chain.forward_kinematics(planned).get_matrix()
        desired=self.u.agent.tcp.pose.p[ids,2]+.012-gap[ids]
        dz=(desired-pose[:,2,3]).clamp(0,.005)
        twist=torch.zeros((len(ids),6),device=action.device)
        twist[:,:3]=base[:,2,:3]*dz[:,None]
        jac=self.chain.jacobian(planned)
        dq=(jac.transpose(1,2)@torch.linalg.solve(jac@jac.transpose(1,2)+.003**2*self.eye,twist[:,:,None]))[:,:,0]
        lo=torch.maximum(self.limits[:,0],origin-.05)
        hi=torch.minimum(self.limits[:,1],origin+.05)
        room=torch.where(dq>0,hi-planned,planned-lo).clamp_min(0)
        factor=torch.where(dq.abs()>1e-8,room/dq.abs().clamp_min(1e-8),1.).amin(dim=1).clamp(0,1)
        next_q=planned+factor[:,None]*dq
        next_pose=base@self.chain.forward_kinematics(next_q).get_matrix()
        diff=next_pose[:,:3,3]-pose[:,:3,3]
        xy=diff[:,:2].norm(dim=1)
        rot=(pose[:,:3,:3]-next_pose[:,:3,:3]).square().sum((1,2)).sqrt()
        good=within&(diff[:,2]>.0001)&(diff[:,2]<.0055)&(xy<=.0005)&(rot<=.01)
        keep=ids[good]
        result[keep,:7]=((next_q[good]-origin[good])/.05).clamp(-1,1)
        metrics[keep]=torch.stack([diff[good,2],xy[good],rot[good]],1)
        assert torch.equal(result[:,7],action[:,7])
        return result,metrics


def rollout(env,net,seed,assist):
    torch.manual_seed(seed)
    obs,info=env.reset(seed=seed,options={'reconfigure':True})
    u=env.unwrapped
    info=annotate(u,info)
    correct=VerticalCorrection(u)
    red,blue,green=u.physical_a,u.physical_b,u.cube_c
    assert (obs['state'][:,:7]-obs['state'][:,8:15]).abs().max()<.01 and not obs['state'][:,22].any()
    active=torch.ones(32,dtype=torch.bool,device=u.device)
    counts=torch.zeros((32,5),dtype=torch.long,device=u.device)
    times=torch.zeros_like(counts)
    eligible=torch.zeros_like(active)
    changed=torch.zeros_like(active)
    thresholds=torch.tensor([10,10,3,10,20],device=u.device)
    start_rgb=[hashlib.sha256(x.tobytes()).hexdigest() for x in obs['rgb_0'].cpu().numpy()]
    records={}
    trace=[]
    fields=['active','red_lift','supported','green_grip','green_bottom','xy','z','top_pose','top_load','good','success','reward',
            'jaw','vertical_target_add','horizontal_target_error','rotation_error','green_x','green_y','green_z','tcp_x','tcp_y','tcp_z']
    with torch.no_grad():
        for t in range(1,301):
            mu=net.get_action({'state':obs['state'],'rgb_0':obs['rgb_0']},info['full_private_state'],deterministic=True,alpha=0.)
            arm_target=u.agent.controller.controllers['arm']._target_qpos
            assert torch.allclose(arm_target,obs['state'][:,8:15],rtol=0,atol=1e-5)
            error=green.pose.p-red.pose.p
            error[:,2]-=.035
            gate=eligible&active&(times[:,3]>0)&(error[:,:2].norm(dim=1)>.020)
            alt,c=correct.calculate(mu,arm_target,gate,error[:,2])
            pick=(c[:,0]>0)&~changed
            if pick.any():
                physical=torch.cat([red.pose.raw_pose,blue.pose.raw_pose,green.pose.raw_pose,u.agent.tcp.pose.raw_pose],dim=1)
                for i in torch.where(pick)[0].tolist():
                    records[i]=dict(t=t,original_action=mu[i].tolist(),state=obs['state'][i].tolist(),poses=physical[i].tolist(),
                        rgb=hashlib.sha256(obs['rgb_0'][i].cpu().numpy().tobytes()).hexdigest())
                changed|=pick
            action=alt if assist else mu
            obs,paid,term,trunc,info=env.step(action)
            info=annotate(u,info)
            table=u._compute_contact_mask(u.gripper_links,u.table_scene.table)
            supported=info['phase_current']&(u.scene.get_pairwise_contact_forces(red,blue).norm(dim=1)>.05)
            red_lift=u.agent.is_grasping(red)&~table&(bottom_clearance(red.pose,.020)>.04)
            grip=u.agent.is_grasping(green)&~table
            bottom=bottom_clearance(green.pose,.015)
            load=u.scene.get_pairwise_contact_forces(green,red).norm(dim=1)>.05
            after_lower=supported&(times[:,1]>0)
            flags=torch.stack([red_lift,supported&(times[:,0]>0),after_lower&grip,after_lower&grip&(bottom>.04),
                               after_lower&info['good_current']&load&(times[:,3]>0)],dim=1)
            counts=torch.where(active[:,None]&flags,counts+1,0)
            times=torch.where((times==0)&(counts>=thresholds),t,times)
            eligible=after_lower&grip
            error=green.pose.p-u._stack_pairs.ca._compute_stack_target_pos()
            sample=torch.cat([torch.stack([active,red_lift,supported,grip,bottom,error[:,:2].norm(dim=1),error[:,2],info['ca_current'],
                load,info['good_current'],info['success'],paid,action[:,7]],1),c,green.pose.p,u.agent.tcp.pose.p],dim=1)
            trace.append(sample.cpu().numpy().copy())
            active&=~(term.bool()|trunc.bool())
    path=art/('height_%d_%d.npz'%(seed,assist))
    np.savez_compressed(path,values=np.stack(trace),fields=fields)
    return dict(seed=seed,assist=assist,episodes=32,records=records,initial_rgb=start_rgb,first=times.tolist(),trace=path.name,
                sha=hashlib.sha256(path.read_bytes()).hexdigest())
