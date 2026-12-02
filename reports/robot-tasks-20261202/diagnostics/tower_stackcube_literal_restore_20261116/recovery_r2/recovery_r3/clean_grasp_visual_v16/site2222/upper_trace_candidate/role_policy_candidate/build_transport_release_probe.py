"""Place an already policy-lifted block using the verified feasibility arm, then compare the two jaw choices."""
from pathlib import Path

here=Path(__file__).resolve().parent
site=here.parents[1]
servo=(site.parent/'transport_research_20261122/ik_fast.py').read_text('utf8')
header=(site/'independent_credit_formal_entry.py').read_text('utf8').split('def rank(scene,lane):')[0]
existing=(here/'held_target_response_body.py').read_text('utf8')
rng=existing[existing.index('def rng_state():'):existing.index('def rollout(')]
main=existing[existing.index('env=make_env()'):].replace('for sign in (-1,1):','for assist in (False,True):').replace('rollout(env,net,seed,sign)','rollout(env,net,seed,assist)')
main=main.replace("for s in report['scenes'])==256","for s in report['scenes'])==512")
body=(here/'vertical_carry_probe_body.py').read_text('utf8')
body=body[body.index('def rollout('):]
body=body.replace('correct=VerticalCorrection(u)',"""ik=TowerFeasibility(u)
    ik.state[:]=ik.DONE
    ik.layer[:]=1
    guided=torch.zeros(32,dtype=torch.bool,device=u.device)
    ever_started=guided.clone()
    release_at=torch.zeros(32,dtype=torch.long,device=u.device)
    release_observations={}""")
a=body.index("            arm_target=")
b=body.index("            obs,paid,",a)
body=body[:a]+"""            take=active&eligible&(times[:,3]>0)&~ever_started
            tcp=u.agent.tcp.pose.p
            if take.any():
                ik.state[take]=ik.LIFT
                ik.age[take]=0
                ik.layer[take]=1
                ik.held_offset[take]=tcp[take]-green.pose.p[take]
                ik.anchor[take]=tcp[take]
                ik.park_target[take]=tcp[take]
                physical=torch.cat([red.pose.raw_pose,blue.pose.raw_pose,green.pose.raw_pose,u.agent.tcp.pose.raw_pose],dim=1)
                for i in torch.where(take)[0].tolist():
                    records[i]=dict(t=t,original_action=mu[i].tolist(),state=obs['state'][i].tolist(),poses=physical[i].tolist(),
                                    rgb=hashlib.sha256(obs['rgb_0'][i].cpu().numpy().tobytes()).hexdigest())
                guided|=take
                ever_started|=take
            # The first failed attempt falls back to the native policy. There are no scripted re-grasps.
            guided&=active&(ik.state>=ik.LIFT)
            phase=ik.state.clone()
            ready=guided&(phase==ik.OPEN)&(release_at==0)
            if ready.any():
                release_at[ready]=t
                for i in torch.where(ready)[0].tolist():
                    release_observations[i]=dict(t=t,mu=mu[i].tolist(),state=obs['state'][i].tolist(),
                        poses=torch.cat([red.pose.raw_pose[i],blue.pose.raw_pose[i],green.pose.raw_pose[i],u.agent.tcp.pose.raw_pose[i]]).tolist(),
                        rgb=hashlib.sha256(obs['rgb_0'][i].cpu().numpy().tobytes()).hexdigest())
            action=mu.clone()
            if guided.any():
                command=ik.step(info)
                action[guided,:7]=command[guided,:7]
            if assist:
                opening=guided&(release_at>0)
                action[opening,7]=-1.
            assert torch.equal(action[release_at==0,7],mu[release_at==0,7])
            diagnostics=torch.stack([guided,phase,mu[:,7],release_at>0,(action[:,:7]-mu[:,:7]).norm(dim=1)],dim=1)
"""+body[b:]
body=body.replace("'vertical_target_add','horizontal_target_error','rotation_error'", "'guided','ik_stage','native_jaw','open_phase','arm_difference'")
body=body.replace('action[:,7]],1),c,green.pose.p','action[:,7]],1),diagnostics,green.pose.p')
body=body.replace("('height_%d_%d.npz'", "('release_%d_%d.npz'")
body=body.replace('episodes=32,records=records,initial_rgb=', 'episodes=32,records=records,release_observations=release_observations,initial_rgb=')
native=header+'from ik_fast import TowerFeasibility\n'+rng+body+'\n'+main
compile(native,'natural_green_transport_release_probe','exec')
source=(here/'queue_vertical_carry.py').read_text('utf8').replace('diag_tower_vertical_carry_1640_2222_20261126_r2','diag_tower_natural_green_release_1640_2222_20261126')
a=source.index("files={'long_entry.py'")
b=source.index("(W/'inputs').mkdir",a)
source=source[:a]+"files={'long_entry.py':"+repr(native)+",'ik_fast.py':"+repr(servo)+",'site_entry.py':(D/'site_entry.py').read_text()}\n"+source[b:]
a=source.index('recipe.update(seeds=')
b=source.index('\nspec={',a)
source=source[:a]+"""recipe.update(seeds=src['evaluation_seeds'],conditions=['guided_arm_policy_jaw','guided_arm_open_at_target'])
"""+source[b:]
a=source.index("method='")
b=source.index("',seed=30001",a)
source=source[:a]+"method='A frozen PPO policy starts at HOME and must naturally carry red, stack the lower pair, then carry green. Only then use the same verified simulated arm controller to transport green; compare native jaw versus opening at the measured target.'".rstrip("'")+source[b:]
compile(source,'queue_natural_green_release','exec')
(here/'queue_natural_green_release.py').write_text(source,'utf8')
