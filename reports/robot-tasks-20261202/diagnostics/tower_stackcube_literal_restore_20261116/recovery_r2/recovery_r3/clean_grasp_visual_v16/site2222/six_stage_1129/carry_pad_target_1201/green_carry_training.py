"""Count upper-phase states reached by the actual PPO rollout, without extra policy calls."""
import torch

from reference_role_training import Context as ParentContext, PROTOCOL, load_training_module


class Context(ParentContext):
    labels = ('post_lift', 'clean_carry', 'within_xy20', 'held_top_pose', 'released_top_pose', 'stable_tower', 'after_lower_release', 'red_toppled')

    def __init__(self, spec, emit, save):
        super().__init__(spec, emit, save)
        self.upper_totals = None

    def observe(self, phase, u, action, info):
        super().observe(phase, u, action, info)
        if phase != 'train':
            return
        pair = u._stack_pairs
        history = pair.upper_carry
        after = (history.qualified_at >= 0) & (history.lifts.last > history.qualified_at)
        supported = info['phase_current'] & (u.scene.get_pairwise_contact_forces(u.physical_a,u.physical_b).norm(dim=-1) > .05)
        held = u.agent.is_grasping(u.cube_c) & ~u._compute_contact_mask(u.gripper_links,u.table_scene.table)
        pose = supported & info['ca_current']
        carry = after & held & supported & ~info['ca_current']
        xy = (u.cube_c.pose.p[:,:2]-u.physical_a.pose.p[:,:2]).norm(dim=-1)
        loads = u.scene.get_pairwise_contact_forces(u.cube_c,u.physical_a).norm(dim=-1) > .05
        free = ~u._compute_contact_mask(u.gripper_links,u.cube_c)
        rows = torch.stack((after,carry,after&held&supported&(xy<=.020),after&held&pose,
                            after&free&pose&loads,after&loads&info['success'],
                            u._released_lower.ready,pair.last_pair_rewards['red_toppled']))
        counts = rows.sum(dim=1)
        if self.upper_totals is None:
            self.upper_totals = torch.zeros_like(counts)
        self.upper_totals.add_(counts)

    def checkpoint_hook(self, agent, optimizer, it, args):
        if it == 3 or it % 82 == 0 or it == self.outer_end:
            self.emit('UPPER_TRAINING_EXPOSURE.jsonl',dict(iteration=it,model_step=it*12288,
                      observed_controls=self.observed_steps,counts=dict(zip(self.labels,self.upper_totals.tolist()))),append=True)
        return super().checkpoint_hook(agent,optimizer,it,args)
