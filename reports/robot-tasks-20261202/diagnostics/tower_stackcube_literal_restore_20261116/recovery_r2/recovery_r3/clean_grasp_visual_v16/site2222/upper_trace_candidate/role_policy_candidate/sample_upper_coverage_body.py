def rollout(env,net,seed):
    torch.manual_seed(seed)
    obs,info=env.reset(seed=seed,options={'reconfigure':True})
    u=env.unwrapped
    info=annotate(u,info)
    torch.manual_seed(seed+901217)
    assert (obs['state'][:,:7]-obs['state'][:,8:15]).abs().max()<.01 and not obs['state'][:,22].any()
    a,b,c=u.physical_a,u.physical_b,u.cube_c
    active=torch.ones(32,device=u.device,dtype=torch.bool)
    run=torch.zeros((32,6),device=u.device,dtype=torch.long)
    first=torch.zeros_like(run)
    remaining=torch.full((32,),300,device=u.device,dtype=torch.long)
    thresholds=torch.tensor([3,10,10,3,10,20],device=u.device)
    trace=[]
    sigma=net.actor_logstd.detach().exp()
    max_diff=0.
    fields=['active','red_grip','red_bottom','lower','green_grip','green_bottom','xy','z','top_pose','top_load','good','success',
            'reward','value','sampled_jaw','mean_jaw','latch_before']
    with torch.no_grad():
        for tick in range(1,301):
            inputs={k:obs[k] for k in ('state','rgb_0')}
            latch=inputs['state'][:,22].clone()
            action,logprob,_,value,_,_=net.get_action_and_value(inputs,private_obs=info['full_private_state'],alpha=1.)
            mean=net._action_domain_last_mean
            checked=torch.distributions.Normal(mean,sigma).log_prob(action).sum(-1)
            max_diff=max(max_diff,float((logprob-checked).abs().max()))
            obs,paid,term,trunc,info=env.step(action)
            info=annotate(u,info)
            table=u._compute_contact_mask(u.gripper_links,u.table_scene.table)
            rg=u.agent.is_grasping(a)&~table
            gg=u.agent.is_grasping(c)&~table
            rh=bottom_clearance(a.pose,.020);gh=bottom_clearance(c.pose,.015)
            lower=info['phase_current']&(u.scene.get_pairwise_contact_forces(a,b).norm(dim=1)>.05)
            top_load=u.scene.get_pairwise_contact_forces(c,a).norm(dim=1)>.05
            err=c.pose.p-u._stack_pairs.ca._compute_stack_target_pos()
            after=lower&(first[:,2]>0)
            flags=torch.stack([rg,rg&(rh>.04),(first[:,1]>0)&lower,after&gg,after&gg&(gh>.04),
                (first[:,4]>0)&after&top_load&info['good_current']],dim=1)
            run=torch.where(active[:,None]&flags,run+1,0)
            first=torch.where((first==0)&(run>=thresholds),tick,first)
            trace.append(torch.stack([active,rg,rh,lower,gg,gh,err[:,:2].norm(dim=1),err[:,2],info['ca_current'],top_load,
                info['good_current'],info['success'],paid,value.flatten(),action[:,7],mean[:,7],latch],1).cpu().numpy().copy())
            done=active&(term.bool()|trunc.bool())
            remaining[done]=tick
            active&=~done
    assert max_diff<.0002
    f=art/('sample_%d.npz'%seed)
    np.savez_compressed(f,values=np.stack(trace),fields=fields)
    return dict(seed=seed,action_seed=seed+901217,episodes=32,trace=f.name,sha=hashlib.sha256(f.read_bytes()).hexdigest(),
        first=first.tolist(),end=remaining.tolist(),effective_std=sigma.flatten().tolist(),logprob_error=max_diff)
