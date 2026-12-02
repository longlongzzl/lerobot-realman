"""Stage rewards for a free drawer, driven only by measured geometry and contact."""
import torch


class TaskScore:
    def __init__(self, distance, extension, held, open_start, hold_gap):
        self.hold_gap = hold_gap
        self.prev_distance = distance.clone()
        self.prev_extension = extension.clone()
        self.contact_extension = extension.clone()
        self.ever_held = held.clone()
        self.stable = open_start.clone()
        self.opened = open_start.clone()
        self.completed = torch.zeros_like(held)
        self.hold_steps = torch.zeros_like(distance, dtype=torch.long)
        self.clear_steps = torch.zeros_like(self.hold_steps)

    def advance(self, distance, readiness, gap, held, extension,
                force, clean, forbidden, shift, outside, crossed):
        acquired = held & clean & ~self.ever_held
        self.ever_held |= held & clean
        self.contact_extension = torch.where(self.hold_steps==0, self.prev_extension, self.contact_extension)
        self.hold_steps = torch.where(held & clean, self.hold_steps+1, 0)
        stable_now = (self.hold_steps >= 20) & ~self.stable
        self.stable |= stable_now
        pulled_while_held = extension-self.contact_extension >= .030
        opened_now = ((self.hold_steps>=20) & pulled_while_held & (extension >= .060) & ~self.opened)
        self.opened |= opened_now
        released = ~held & (force < .5) & (gap >= .040)
        # Each point of the U lies within 49 mm of the middle 80 mm segment:
        # sqrt((64-40)^2 + 41^2 + 8^2) mm. Distance-to-segment minus 49 mm
        # therefore lower-bounds pad-midpoint clearance to the whole U.
        clearance_lower_bound = distance-.049
        clear = self.opened & released & clean & (extension >= .060) & (clearance_lower_bound >= .020)
        self.clear_steps = torch.where(clear, self.clear_steps+1, 0)
        finished_now = (self.clear_steps >= 5) & ~self.completed
        self.completed |= finished_now

        near = (1-distance/.16).clamp(0,1)
        desired_gap = .048 + readiness*(self.hold_gap-.048)
        aperture = 1-torch.tanh(30*(gap-desired_gap).abs())
        advance = 5*(self.prev_distance-distance).clamp(-.035,.035)
        narrow = ((.030-gap)/.020).clamp(0,1)
        approach = (.10*(1-torch.tanh(12*distance)) + .06*near*aperture + advance
                    + .025*readiness - .08*near*(1-readiness)*narrow)
        reward = torch.where(held, .37 + .20*acquired.float(), approach)
        pull_progress = 12*(extension-self.prev_extension).clamp(-.010,.010)
        pull_reward = .37 + .16*(extension/.060).clamp(0,1) + pull_progress
        reward = torch.where(self.stable & held, pull_reward, reward)
        # Opening the jaws earns credit only after stable contact and a 60 mm pull.
        away = (distance/.069).clamp(0,1)
        release_reward = torch.where(released, .54+.18*away, .34+.08*(gap/.048).clamp(0,1))
        release_reward *= (extension/.060).clamp(0,1)
        reward = torch.where(self.opened, release_reward, reward)
        reward += 1.5*stable_now + 1.5*opened_now + 2.*finished_now
        reward = torch.where(clean, reward, 0.)
        reward -= .45*forbidden.float() + .08*((shift-.004)/.010).clamp(0,3)
        reward = torch.where(outside, -2.*crossed.float(), reward)
        self.prev_distance = distance.clone()
        self.prev_extension = extension.clone()
        return reward, self.clear_steps >= 5
