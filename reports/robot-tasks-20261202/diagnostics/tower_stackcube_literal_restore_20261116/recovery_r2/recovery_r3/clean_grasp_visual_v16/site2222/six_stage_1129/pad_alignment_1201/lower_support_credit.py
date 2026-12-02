"""Candidate scoring for a physically completed, released first layer."""
import torch

def completed_lower_score(current_score, phase_current, support_force):
    supported = phase_current & (support_force.norm(dim=-1) > .05)
    return torch.where(supported, torch.full_like(current_score, 8.), current_score)
