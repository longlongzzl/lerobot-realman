"""Track physical Pick-style grasp and lift events for one Stack episode."""
import torch


class GraspEvents:
    def __init__(self, n, device):
        self.tick = torch.zeros(n, dtype=torch.long, device=device)
        self.grasp_run = torch.zeros_like(self.tick)
        self.lift_run = torch.zeros_like(self.tick)
        self.grasp_seen = torch.zeros_like(self.tick, dtype=torch.bool)
        self.lift_seen = torch.zeros_like(self.grasp_seen)
        self.grasp_event = torch.zeros_like(self.grasp_seen)
        self.lift_event = torch.zeros_like(self.lift_seen)

    def reset(self, idx):
        for t in vars(self).values():
            t[idx] = 0

    def observe(self, elapsed, pair, lifted):
        fresh = elapsed > self.tick
        continuous = elapsed == self.tick + 1
        self.grasp_run = torch.where(fresh, pair * (1 + continuous * self.grasp_run), self.grasp_run)
        self.lift_run = torch.where(fresh, lifted * (1 + continuous * self.lift_run), self.lift_run)
        self.grasp_event = torch.where(fresh, (self.grasp_run >= 3) & ~self.grasp_seen, self.grasp_event)
        self.lift_event = torch.where(fresh, (self.lift_run >= 10) & ~self.lift_seen, self.lift_event)
        self.grasp_seen |= self.grasp_event
        self.lift_seen |= self.lift_event
        self.tick = torch.where(fresh, elapsed, self.tick)
        return self.grasp_event, self.lift_event


def install(cls):
    from reflong_grasp_reward import grasp_reward
    original_init = cls._initialize_episode
    original_evaluate = cls.evaluate

    def initialize(self, idx, options):
        original_init(self, idx, options)
        if not hasattr(self, "_pick_events"):
            self._pick_events = GraspEvents(self.num_envs, self.device)
        self._pick_events.reset(idx)

    def evaluate(self):
        info = original_evaluate(self)
        pair = info["grasp_bilateral_contact"]
        grasp, lift = self._pick_events.observe(self.elapsed_steps, pair, pair & info["is_cubeA_lifted"])
        info.update(grasp_event=grasp, lift_event=lift)
        return info

    def dense(self, obs, action, info):
        cube = self.cube_a.pose.p
        return grasp_reward(info, (self.agent.tcp.pose.p - cube).norm(dim=-1), cube[:,2] - self.cube_half_sizes)

    def normalized(self, obs, action, info):
        return dense(self, obs, action, info) / 6.

    cls._initialize_episode = initialize
    cls.evaluate = evaluate
    cls.compute_dense_reward = dense
    cls.compute_normalized_dense_reward = normalized


def verify():
    from reflong_grasp_reward import grasp_reward
    state = GraspEvents(2, "cpu")
    contact = torch.tensor([True, False])
    zero = torch.zeros(2, dtype=torch.bool)
    for step in range(1, 13):
        grasp, lift = state.observe(step, contact, contact & (step>=3))
        assert grasp.tolist() == [step==3, False]
        assert lift.tolist() == [step==12, False]
        assert all(torch.equal(a,b) for a,b in zip((grasp,lift),state.observe(step,contact,contact)))
    info=dict(grasp_bilateral_contact=contact,grasp_event=grasp,lift_event=lift,touching_table=zero)
    paid=grasp_reward(info,torch.zeros(2),torch.full((2,),.04))
    torch.testing.assert_close(paid,torch.tensor([14.,1.]))
    state.reset(slice(None))
    assert all(not x.any() for x in vars(state).values())
