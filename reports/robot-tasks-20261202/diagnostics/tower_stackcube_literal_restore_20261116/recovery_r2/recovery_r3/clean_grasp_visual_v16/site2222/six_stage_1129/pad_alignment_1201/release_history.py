"""Record ten consecutive completed-lower control steps once per original episode."""
import torch


class ReleaseHistory:
    def __init__(self, elapsed):
        clock = elapsed.reshape(-1).long()
        self.last = torch.full_like(clock, -1)
        self.run = torch.zeros_like(clock)
        self.ready = torch.zeros_like(clock, dtype=torch.bool)

    def reset(self, indices):
        self.last[indices] = -1
        self.run[indices] = 0
        self.ready[indices] = False

    @torch.no_grad()
    def observe(self, elapsed, released):
        clock = elapsed.reshape(-1).long()
        phase = released.reshape(-1).bool()
        if clock.shape != self.last.shape or phase.shape != self.last.shape:
            raise ValueError('Release history requires one timestamp and phase bit per lane')
        restarted = clock < self.last
        repeated = clock == self.last
        consecutive = (clock == self.last + 1) & ~restarted
        count = torch.where(consecutive, self.run, 0) + 1
        new_run = torch.where(phase & (clock > 0), count, 0)
        self.run = torch.where(repeated, self.run, new_run)
        self.ready = (self.ready & ~restarted) | (self.run >= 10)
        self.last = clock.clone()
        return self.ready
