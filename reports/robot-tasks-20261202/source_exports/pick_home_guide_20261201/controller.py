"""20 Hz RM75 Pick simulation inference. Each public step returns an ordinary [N,8] action."""
from pathlib import Path
import torch

from adapter_base import HomeAdapter, features


class CarryHome:
    def __init__(self, adapter_path=None, mode="original", device="cpu"):
        if mode not in ("original", "catchup"):
            raise ValueError("mode must be original or catchup")
        if adapter_path is None:
            adapter_path = Path(__file__).with_name("home_adapter.pt")
        self.adapter = HomeAdapter(adapter_path, device)
        self.device = self.adapter.mean.device
        self.mode = mode
        self.home = None

    def reset(self, home, lanes=None):
        """home is the full [N,7] measured post-reset arm pose. lanes optionally selects rows."""
        if home.ndim != 2 or home.shape[1] != 7 or home.device != self.device:
            raise ValueError("Expected a [N,7] tensor on the policy device")
        if self.home is None:
            if lanes is not None:
                raise ValueError("The first reset must initialize all environments")
            self.home = home.clone()
            self.prev = home.clone()
            self.start = home.clone()
            self.tick = torch.zeros_like(home[:, 0], dtype=torch.long)
            self.ready_run = self.tick.clone()
            self.aligned_run = self.tick.clone()
            self.path_tick = self.tick.clone()
            self.on = torch.zeros_like(self.tick, dtype=torch.bool)
            self.moving = self.on.clone()
            self.last_grip = torch.zeros_like(home[:, 0])
            self.duration = torch.ones_like(self.last_grip)
        if home.shape != self.home.shape:
            raise ValueError("Keep batch size fixed or initialize a new controller")
        mask = torch.ones_like(self.on) if lanes is None else lanes
        if mask.dtype != torch.bool or mask.shape != self.on.shape or mask.device != self.device:
            raise ValueError("lanes must be a boolean [N] mask on the policy device")
        self.home[mask] = home[mask]
        self.prev[mask] = home[mask]
        self.start[mask] = home[mask]
        for value in (self.tick, self.ready_run, self.aligned_run, self.path_tick,
                      self.on, self.moving, self.last_grip):
            value[mask] = 0
        self.duration[mask] = 1

    def _synchronized_action(self, q, drive, just):
        self.start = torch.where(just[:, None], q, self.start)
        span = (self.home - self.start).abs().amax(dim=1)
        # Peak derivative of the quintic over [0,1] is 1.875.
        duration = (1.875 * span / 0.025).ceil().clamp_min(55)
        self.duration = torch.where(just, duration, self.duration)
        aligned = self.on & ((drive - self.start).abs().amax(dim=1) <= 0.025)
        self.aligned_run = torch.where(aligned, self.aligned_run + 1, 0)
        self.moving |= self.aligned_run >= 3
        t = (self.path_tick / self.duration).clamp(0, 1)
        s = t**3 * (10 + t * (-15 + 6 * t))
        reference = self.start + s[:, None] * (self.home - self.start)
        arm = ((reference - drive) / 0.05).clamp(-1, 1)
        self.path_tick += self.moving.long()
        return torch.cat((arm, torch.full_like(arm[:, :1], self.adapter.grip)), dim=1)

    @torch.no_grad()
    def step(self, parent, q, drive, gripper_q, tcp_z):
        """Inputs are [N,8], [N,7], [N,7], [N], [N]. q and drive are radians, TCP z is metres."""
        if self.home is None:
            raise RuntimeError("Call reset with the measured home pose first")
        n = len(self.home)
        if (q.shape != self.home.shape or drive.shape != q.shape or parent.shape != (n, 8)
                or gripper_q.shape != (n,) or tcp_z.shape != (n,)):
            raise ValueError("Check input shapes, including scalar gripper position per environment")
        x = features(q, self.home, drive, q - self.prev, gripper_q, tcp_z, self.last_grip)
        self.ready_run = torch.where(self.adapter.ready(x), self.ready_run + 1, 0)
        just = ~self.on & (self.ready_run >= self.adapter.persistence) & (self.tick >= 3)
        self.on |= just
        if self.mode == "original":
            home_action = self.adapter.action(self.home, drive)
        else:
            home_action = self._synchronized_action(q, drive, just)
        action = torch.where(self.on[:, None], home_action, parent)
        self.prev = q.clone()
        self.last_grip = action[:, -1].clone()
        self.tick += 1
        return action

