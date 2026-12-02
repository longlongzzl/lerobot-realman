"""Physical grasp rewards and per-control-step event accounting."""
import torch


def home_reward(qpos, target, pair, grasp_steps):
    error = torch.linalg.vector_norm(qpos - target, dim=-1)
    valid = torch.isfinite(error) & pair & (grasp_steps >= 3)
    safe_error = torch.nan_to_num(error, nan=100., posinf=100., neginf=100.)
    return error, torch.where(valid, torch.exp(-2 * safe_error), torch.zeros_like(error))


class GraspEvents:
    def __init__(self, n, device):
        self.last_step = torch.full((n,), -1, dtype=torch.long, device=device)
        self.grasp_steps = torch.zeros_like(self.last_step)
        self.lift_steps = torch.zeros_like(self.last_step)
        self.grasp_ever = torch.zeros(n, dtype=torch.bool, device=device)
        self.lift_ever = torch.zeros_like(self.grasp_ever)
        self.grasp_event = torch.zeros_like(self.grasp_ever)
        self.lift_event = torch.zeros_like(self.grasp_ever)

    def reset(self, idx):
        self.last_step[idx] = -1
        for name in ('grasp_steps', 'lift_steps', 'grasp_ever', 'lift_ever', 'grasp_event', 'lift_event'):
            getattr(self, name)[idx] = 0

    def update(self, step, pair, lifted_pair):
        fresh = step > self.last_step
        consecutive = step == self.last_step + 1
        # A reset observation (step zero) is not an executed control frame.
        active = fresh & (step > 0)
        gs = torch.where(pair & active, torch.where(consecutive, self.grasp_steps, 0) + 1, 0)
        ls = torch.where(lifted_pair & active, torch.where(consecutive, self.lift_steps, 0) + 1, 0)
        ge = active & (gs >= 3) & ~self.grasp_ever
        le = active & (ls >= 10) & ~self.lift_ever
        self.grasp_steps = torch.where(fresh, gs, self.grasp_steps)
        self.lift_steps = torch.where(fresh, ls, self.lift_steps)
        self.grasp_event = torch.where(fresh, ge, self.grasp_event)
        self.lift_event = torch.where(fresh, le, self.lift_event)
        self.grasp_ever |= ge
        self.lift_ever |= le
        self.last_step = torch.where(fresh, step, self.last_step)
        return dict(grasp_event=self.grasp_event.clone(), lift_event=self.lift_event.clone())


def table_force_penalty(force_N, touching):
    """Raw contact cost; smooth increasing heavy-impact tail up to 1000N."""
    force=torch.nan_to_num(force_N,nan=1000.,posinf=1000.,neginf=0.).clamp(0,1000)
    return touching.float() * (4.0 + .2*force.clamp(max=100) + 10*torch.log1p((force-100).clamp(min=0)/100))


def approach_penalty(height, vertical_velocity):
    # Mild shaping only within 8cm of table; no penalty for slow descent/lifting.
    near=((.08-height)/.04).clamp(0,1)
    fast=((-vertical_velocity-.04)/.10).clamp(0,1)
    return 2.0*near*fast.square()



def physical_reward(distance, height, info):
    valid = torch.isfinite(distance) & torch.isfinite(height)
    distance = torch.nan_to_num(distance, nan=100., posinf=100., neginf=100.)
    height = torch.nan_to_num(height, nan=0., posinf=0., neginf=0.)
    pair = info['grasp_bilateral_contact'].float()
    reward = (1 - torch.tanh(5 * distance) + 2 * pair
              + 3 * pair * (height / .04).clamp(0, 1)
              + 4 * info['grasp_event'].float() + 8 * info['lift_event'].float()
              - table_force_penalty(info['table_contact_force_N'], info['touching_table']))
    return torch.where(valid, reward, torch.zeros_like(reward))
