"""Two learned suffixes see the same genuinely held green block after a shared learned prefix."""
def frozen_policy(env, observation, cp_spec):
    inputs={k:observation[k] for k in ('state','rgb_0')}
    policy=load_model_source().Agent('softmax',.2,env,inputs,'4',10,5,env.unwrapped.device,0,30,1,1,
        critic_use_pi=1,roi_keys=('gripper','cube_a','cube_b','cube_c')).to(env.unwrapped.device)
    path=Path(cp_spec['path'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==cp_spec['sha256']
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    policy.load_state_dict(checkpoint['agent'],strict=True)
    assert policy.uses_release_history and checkpoint['model_step']==cp_spec['step']
    assert tensor_digest(policy.state_dict())==cp_spec['model']
    policy.eval()
    return policy

def rollout(env,donor,suffix,seed,label):
    torch.manual_seed(seed)
    obs,info=env.reset(seed=seed,options={'reconfigure':True})
    u=env.unwrapped
    info=annotate(u,info)
    assert (obs['state'][:,:7]-obs['state'][:,8:15]).abs().max()<.01 and not obs['state'][:,22].any()
    init=[hashlib.sha256(im.tobytes()).hexdigest() for im in obs['rgb_0'].cpu().numpy()]
    red,blue,green=u.physical_a,u.physical_b,u.cube_c
    active=torch.ones(32,device=u.device,dtype=torch.bool)
    run=torch.zeros((32,6),device=u.device,dtype=torch.long)
    first=torch.zeros_like(run)
    thresholds=torch.tensor([3,10,10,3,10,20],device=u.device)
    fields=['active','lower','held','bottom','xy','z','top_pose','top_load','good','success','jaw','jaw_clear']
    events={}
    traces=[]
    actions=[]
    with torch.no_grad():
        for t in range(1,301):
            inputs={k:obs[k] for k in ('state','rgb_0')}
            priv=info['full_private_state']
            native=donor.get_action(inputs,priv,deterministic=True,alpha=0.)
            switched=(first[:,4]>0)&active
            entering=switched&(first[:,4]==t-1)
            for i in torch.where(entering)[0].tolist():
                events[i]=dict(t=t,rgb=hashlib.sha256(obs['rgb_0'][i].cpu().numpy().tobytes()).hexdigest(),
                    state=obs['state'][i].tolist(),poses=priv[i,:28].tolist(),donor_action=native[i].tolist())
            action=native
            if switched.any():
                learned=suffix.get_action(inputs,priv,deterministic=True,alpha=0.)
                action=torch.where(switched[:,None],learned,native)
            actions.append(action.cpu().numpy().copy())
            obs,_,term,trunc,info=env.step(action)
            info=annotate(u,info)
            table=u._compute_contact_mask(u.gripper_links,u.table_scene.table)
            rg=u.agent.is_grasping(red)&~table
            gg=u.agent.is_grasping(green)&~table
            red_high=bottom_clearance(red.pose,.020)>.04
            bottom=bottom_clearance(green.pose,.015)
            lower=info['phase_current']&(u.scene.get_pairwise_contact_forces(red,blue).norm(dim=1)>.05)
            top_load=u.scene.get_pairwise_contact_forces(green,red).norm(dim=1)>.05
            jaw_clear=~u._compute_contact_mask(u.gripper_links,green)
            lower_finished=lower&(first[:,2]>0)
            good=lower_finished&top_load&info['good_current']
            flags=torch.stack([rg,rg&red_high,(first[:,1]>0)&lower,lower_finished&gg,
                lower_finished&gg&(bottom>.04),(first[:,4]>0)&good],dim=1)
            run=torch.where(active[:,None]&flags,run+1,0)
            first=torch.where((first==0)&(run>=thresholds),t,first)
            offset=green.pose.p-u._stack_pairs.ca._compute_stack_target_pos()
            traces.append(torch.stack([active,lower,gg,bottom,offset[:,:2].norm(dim=1),offset[:,2],info['ca_current'],
                top_load,info['good_current'],info['success'],action[:,7],jaw_clear],dim=1).cpu().numpy().copy())
            active&=~(term.bool()|trunc.bool())
    path=art/('held_%s_%d.npz'%(label,seed))
    np.savez_compressed(path,fields=fields,values=np.stack(traces),issued=np.stack(actions))
    return dict(seed=seed,label=label,episodes=32,initial_rgb=init,first=first.tolist(),events=events,trace=path.name,
                sha=hashlib.sha256(path.read_bytes()).hexdigest())

env=make_env()
try:
    obs,_=env.reset(seed=1)
    policies={k:frozen_policy(env,obs,v) for k,v in spec['learners'].items()}
    cp=torch.load(spec['learners']['donor']['path'],map_location='cpu',weights_only=False)
    restore((cp['rng_python'],cp['rng_numpy'],cp['rng_torch'],cp['rng_cuda']))
    del cp
    rep=dict(models=spec['learners'],training_steps=0,optimizer_steps=0,scenes=[])
    for seed in spec['seeds']:
        same=rng_state()
        for label in ('old','new'):
            restore(same)
            rep['scenes'].append(rollout(env,policies['donor'],policies[label],seed,label))
            staging=art/'REPORT.pending'
            staging.write_text(json.dumps(rep,allow_nan=False))
            staging.replace(art/'REPORT.json')
    assert sum(s['episodes'] for s in rep['scenes'])==512
    assert all(tensor_digest(p.state_dict())==spec['learners'][key]['model'] for key,p in policies.items())
finally:
    env.close()
    torch.cuda.synchronize()
(art/'TEARDOWN_READY.json').write_text(json.dumps(dict(done=True)))
os._exit(0)
