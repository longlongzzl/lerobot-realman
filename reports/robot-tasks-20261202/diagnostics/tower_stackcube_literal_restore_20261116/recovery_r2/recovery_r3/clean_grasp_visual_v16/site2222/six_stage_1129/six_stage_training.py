"""Read-only phase and contact counts for the deployed PPO learner."""
import torch
from reference_role_training import Context as ReferenceContext, PROTOCOL, load_training_module


class Context(ReferenceContext):
    def __init__(self, spec, emit, save):
        super().__init__(spec, emit, save)
        self.counts = None

    def observe(self, phase, u, action, info):
        super().observe(phase, u, action, info)
        if phase != 'train':
            return
        signal = u._stack_pairs.last_pair_rewards
        stage = signal['stage']
        rows = {f'stage_{i}': stage == i for i in range(1, 7)}
        rows.update({key: signal[key] for key in ('wrong_gripper','wrong_block','arm_hit','red_toppled','valid_release','near_goal','full_ordered')})
        rows['hit_stack_during_green_pickup'] = (stage >= 4) & (stage <= 5) & signal['wrong_gripper']
        self.keys = tuple(rows)
        batch = torch.stack(list(rows.values())).sum(dim=1)
        self.counts = batch if self.counts is None else self.counts + batch

    def checkpoint_hook(self, agent, optimizer, it, args):
        if it == 3 or it % 82 == 0 or it == self.outer_end:
            self.emit('SIX_STAGE_EXPOSURE.jsonl',dict(iteration=it,controls=it*12288,
                      counts=dict(zip(self.keys,self.counts.tolist()))),append=True)
        return super().checkpoint_hook(agent, optimizer,it,args)

