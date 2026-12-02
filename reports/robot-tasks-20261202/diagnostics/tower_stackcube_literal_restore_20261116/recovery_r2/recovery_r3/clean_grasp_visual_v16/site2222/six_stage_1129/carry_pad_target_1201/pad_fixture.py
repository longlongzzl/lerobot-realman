"""Idealized parallel fingers for phase-transition and reset tests."""
from types import SimpleNamespace
import torch


def attach_fingers(agent, tcp, jaw):
    class FixturePose:
        def __init__(self, side):
            self.side = side

        @property
        def raw_pose(self):
            pos = tcp.clone()
            pos[:, 2] += .051-.012
            openness = 1 - jaw[:,7]/.91
            pos[:, 0] += self.side*(.0255+.004+.041*openness)
            q = pos.new_tensor([.70710678,-.70710678,0,0] if self.side==1 else [0,0,-.70710678,.70710678])
            return torch.cat((pos,q.expand(pos.shape[0],4)),1)
    agent.finger1_link=SimpleNamespace(pose=FixturePose(1))
    agent.finger2_link=SimpleNamespace(pose=FixturePose(-1))

