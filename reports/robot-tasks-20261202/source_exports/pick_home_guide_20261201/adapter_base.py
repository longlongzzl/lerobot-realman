"""Frozen Pick gate and one-dimensional motor readout. No fitting at load time."""
from pathlib import Path
import hashlib

import torch
from torch import nn


PARENT_SHA = "8471e2804ad818e425804d505bf25fb42409a2cd6943ce19ce6fe7bd6f6d7215"
ADAPTER_SHA = "5a7964d10f478a769dab43b246fd34481036f2984db746428af31d693f0a7fc7"


def verify_file(path, expected):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def features(q, home, drive, dq_per_step, grip, tcp_z, last_grip):
    return torch.cat((q - home, drive - q, dq_per_step, grip[:, None],
                      tcp_z[:, None], last_grip.clamp(-1, 1)[:, None]), dim=-1)


class HomeAdapter:
    def __init__(self, path, device):
        verify_file(path, ADAPTER_SHA)
        data = torch.load(path, weights_only=True, map_location=device)
        if data["parent_sha"] != PARENT_SHA:
            raise ValueError("Adapter and parent identities differ")
        self.mean = data["normalization_mean"]
        self.std = data["normalization_std"]
        self.gate = nn.Sequential(nn.Linear(24, 48), nn.Tanh(), nn.Linear(48, 24),
                                  nn.Tanh(), nn.Linear(24, 1)).to(device).eval()
        self.gate.load_state_dict(data["gate"], strict=True)
        self.table = data["table"]
        self.knots = data["knots"]
        self.grip = data["grip"]
        self.threshold = data["threshold"]
        self.persistence = data["persistence"]

    def ready(self, x):
        score = self.gate(((x - self.mean) / self.std).clamp(-8, 8))
        return score.flatten().sigmoid() >= self.threshold

    def action(self, home, drive):
        delta = (home - drive).clamp(self.knots[0], self.knots[-1])
        spacing = (self.knots[-1] - self.knots[0]) / (len(self.knots) - 1)
        index = (delta - self.knots[0]) / spacing
        left = index.floor().long().clamp(0, len(self.knots) - 2)
        fraction = (index - left).clamp(0, 1)
        arm = self.table[left] * (1 - fraction) + self.table[left + 1] * fraction
        return torch.cat((arm, torch.full_like(arm[:, :1], self.grip)), dim=-1)

