"""Check the actual packaged reward and shared sampling/PPO action path on CPU."""
import json
import math

import torch
from torch import nn
from torch.distributions import Normal

from action_domain import GRIPPER_STD_FLOOR, stable_agent_class
from stack_grasp_reward import pair_reward


def verify_reward():
    cube = torch.tensor([[0., 0., .025]] * 8)
    tcp = cube + torch.tensor([.1, 0., 0.])
    goal = cube + torch.tensor([.1, 0., .03])
    goal[6:] = cube[6:]
    clearance = torch.tensor([0., 0., .05, 0., 0., .05, 0., 0.])
    opening = torch.tensor([0., 1., .1, .1, .1, .1, .25, .75])
    zero = torch.zeros_like(opening)
    info = dict(
        touching_table=torch.tensor([0, 0, 0, 0, 1, 0, 0, 0], dtype=torch.bool),
        is_cubeA_grasped=torch.tensor([0, 0, 1, 1, 1, 1, 1, 0], dtype=torch.bool),
        cubeA_on_cubeB=torch.tensor([0, 0, 0, 0, 0, 0, 1, 1], dtype=torch.bool),
        release_ready=torch.tensor([0, 0, 0, 0, 0, 0, 1, 0], dtype=torch.bool),
    )
    reach = 2 * (1 - math.tanh(.5))
    carry = 3 + 2 * (1 - math.tanh(5 * math.hypot(.1, .06)))
    expected = torch.tensor([reach, reach, carry, carry - 1, reach - 2, carry, 5.25, 7.])
    paid = pair_reward(tcp, cube, goal, clearance, opening, zero, zero, info)
    torch.testing.assert_close(paid, expected, atol=1e-6, rtol=0)
    assert paid[1] == paid[0] and paid[2] > paid[3] > paid[0]


def verify_policy():
    class Fixture(nn.Module):
        def __init__(self):
            super().__init__()
            self.actor_mean = nn.Linear(3, 8)
            self.actor_logstd = nn.Parameter(torch.zeros(1, 8))

        def distribution(self, obs):
            mean = self.actor_mean(obs)
            return Normal(mean, self.actor_logstd.exp().expand_as(mean))

    torch.manual_seed(20261126)
    model = stable_agent_class(Fixture)()
    with torch.no_grad():
        model.parametrizations.actor_logstd.original[0, -1] = -9.
    obs = torch.randn(4096, 3)
    dist = model.distribution(obs)
    assert bool((dist.mean.abs() <= 1).all())
    assert abs(float(dist.scale[0, -1].detach()) - GRIPPER_STD_FLOOR) < 1e-6
    action = dist.sample()
    old = dist.log_prob(action).detach()
    torch.testing.assert_close(model.distribution(obs).log_prob(action), old, atol=0, rtol=0)
    assert bool((action[:, -1] > 0).any() and (action[:, -1] < 0).any())
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    before = model.actor_mean.weight.detach().clone()
    assert not optimizer.state
    (-dist.log_prob(action[:]).mean()).backward()
    optimizer.step()
    assert optimizer.state and not torch.equal(before, model.actor_mean.weight)


if __name__ == "__main__":
    assert not torch.cuda.is_initialized()
    verify_reward()
    verify_policy()
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(passed=True, reward_cases=8, synthetic_cpu_optimizer_steps=1,
                          hardware_or_simulation_steps=0)))
