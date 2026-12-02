from pathlib import Path
import hashlib,ast
from compare_platform import load
h=Path(__file__).resolve().parent
o=h/'ppo_numerics_audit'
s,r,a=load('source_for_port')
p=a['reference/working_stack_training.py'].decode('utf-8-sig')
def once(s,x,y):
    assert s.count(x)==1,x
    return s.replace(x,y)
i=p.index('                for k in infos["final_observation"]:')
j=p.index('\n',p.index('agent.get_value(final_obs_gpu, infos["final_private_state"]).view(-1)',i))
replacement="""                terminal_counts += torch.stack(((done_mask & terminations.bool()).sum(),
                                                (done_mask & truncations.bool() & ~terminations.bool()).sum()))
                _tower_bootstrap(final_values[step], done_mask, terminations, truncations,
                                 infos["final_observation"], infos["final_private_state"], agent, device)"""
p=p[:i]+replacement+p[j:]
p=once(p,'        final_values = torch.zeros((args.num_steps, args.num_envs), device=device)','        terminal_counts = torch.zeros(2, dtype=torch.long, device=device)\n        final_values = torch.zeros((args.num_steps, args.num_envs), device=device)')
p=once(p,'            returns = advantages + values','''            returns = advantages + values
            terminal_n, timeout_n = terminal_counts.tolist()
            _STACK['rollout_metrics'] = dict(terminated_count=terminal_n, timeout_only_count=timeout_n,
                rollout_value_absmax=values.abs().max().item(), final_bootstrap_absmax=final_values.abs().max().item(),
                return_absmax=returns.abs().max().item())''')
p=once(p,'                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)',"""                norms = _tower_clip_groups(optimizer, args.max_grad_norm)
                _STACK.setdefault('clip_group_norms', []).append(torch.stack(norms).detach())""")
p=once(p,'def _stack_make_optimizer(agent, lr):','''@torch.no_grad()
def _tower_bootstrap(row, done, terminated, truncated, final_obs, final_private, agent, device):
    row.masked_fill_(done, 0.)
    timeout = done & truncated.bool() & ~terminated.bool()
    if timeout.any():
        obs = {key: value[timeout.to(value.device)].to(device) for key, value in final_obs.items()}
        private = final_private[timeout.to(final_private.device)].to(device)
        row[timeout] = agent.get_value(obs, private).reshape(-1)


def _tower_clip_groups(optimizer, max_norm):
    actor, critic = optimizer.param_groups
    if (actor['name'], critic['name']) != ('actor', 'critic'):
        raise ValueError('Tower PPO needs its named actor and critic optimizer groups')
    return (nn.utils.clip_grad_norm_(actor['params'], max_norm, error_if_nonfinite=True),
            nn.utils.clip_grad_norm_(critic['params'], max_norm, error_if_nonfinite=True))


def _stack_make_optimizer(agent, lr):''')
p=once(p,"    for k in ('n_minibatch_updates', 'grad_actor', 'grad_critic', 'clip_coef_mean', 'bound_loss',","""    rec.update(_STACK['rollout_metrics'])
    rec['clip_coef_mean_semantics'] = 'hypothetical shared coefficient at the mean total norm'
    norm_history = _STACK.get('clip_group_norms', [])
    if norm_history:
        factors = (max_norm / (torch.stack(norm_history) + 1.e-6)).clamp(max=1).mean(dim=0)
        rec['actor_clip_coef_mean'], rec['critic_clip_coef_mean'] = factors.tolist()
    for k in ('n_minibatch_updates', 'grad_actor', 'grad_critic', 'clip_coef_mean', 'bound_loss',""")
compile(p,'tower_ppo_training.py','exec')
(o/'tower_ppo_training.py').write_bytes(p.encode())
fixed=hashlib.sha256(p.encode()).hexdigest()
bridge=a['full_training_bridge.py'].decode()
bridge=once(bridge,'    tree = transform_train(ast.parse(raw))',"""    effective_path = ROOT / 'reference/tower_ppo_training.py'
    effective = effective_path.read_bytes()
    if hashlib.sha256(effective).hexdigest() != '"""+fixed+"""':
        raise ValueError('effective Tower PPO source pin')
    tree = transform_train(ast.parse(effective))""")
bridge=once(bridge,"m.__file__ = str(ROOT / 'reference/working_stack_training.py')","m.__file__ = str(effective_path)")
(o/'full_training_bridge_fixed.py').write_bytes(bridge.encode())
print(fixed)

