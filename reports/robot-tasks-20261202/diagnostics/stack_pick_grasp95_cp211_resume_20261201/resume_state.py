"""Validate and restore the pinned, completed Stack training state."""
import hashlib
import random
from pathlib import Path

import numpy as np
import torch

BATCH = 128 * 320
ORIGIN = 211
PARENT_UPDATES = 26906
PARENT_SHA = "df52e2f62ab3fa3b7dc2d5ca3801f9ebe24d9ea84dd8c3c7db50f043d81e4faa"


def read_parent(path):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != PARENT_SHA:
        raise ValueError("Stack parent checkpoint SHA-256 differs")
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["iteration"] != ORIGIN or state["step"] != ORIGIN * BATCH:
        raise ValueError("Unexpected parent checkpoint point")
    model = state["agent"]
    assert len(model) == 61 and {"box_to_actor", "parametrizations.actor_logstd.original"} <= model.keys()
    assert all(x.isfinite().all() for x in model.values())

    optimizer = state["optimizer"]
    groups = optimizer["param_groups"]
    assert [g["name"] for g in groups] == ["actor", "critic"]
    assert all(g["lr"] == .0001 and g["eps"] == 1e-5 for g in groups)
    tensors = optimizer["state"]
    assert tensors and max(int(s["step"]) for s in tensors.values()) == PARENT_UPDATES
    assert all(t.isfinite().all() for values in tensors.values() for t in values.values())
    assert state["budget"]["actual_optimizer_updates"] == PARENT_UPDATES
    assert state["budget"]["charged_model_steps"] == state["budget"]["completed_model_steps"] == state["step"]
    assert all(isinstance(state[key], tuple) for key in ("rng_np", "rng_py"))
    assert len(state["rng_cuda"]) == 1
    assert all(x.dtype == torch.uint8 and x.numel() for x in [state["rng_torch"], *state["rng_cuda"]])
    return state


def restore(parent, agent, optimizer):
    agent.load_state_dict(parent["agent"], strict=True)
    optimizer.load_state_dict(parent["optimizer"])
    assert all(torch.equal(v.detach().cpu(), parent["agent"][k]) for k, v in agent.state_dict().items())
    restored = optimizer.state_dict()
    expected = parent["optimizer"]
    assert restored["param_groups"] == expected["param_groups"]
    assert restored["state"].keys() == expected["state"].keys()
    for key, state in restored["state"].items():
        assert state.keys() == expected["state"][key].keys()
        assert all(torch.equal(t.cpu(), expected["state"][key][name]) for name, t in state.items())

    torch.set_rng_state(parent["rng_torch"])
    assert torch.cuda.device_count() == len(parent["rng_cuda"])
    torch.cuda.set_rng_state_all(parent["rng_cuda"])
    np.random.set_state(parent["rng_np"])
    random.setstate(parent["rng_py"])
    assert torch.equal(torch.get_rng_state(), parent["rng_torch"])
    assert all(torch.equal(current, old) for current, old in zip(torch.cuda.get_rng_state_all(), parent["rng_cuda"]))
    assert np.array_equal(np.random.get_state()[1], parent["rng_np"][1])
    assert random.getstate() == parent["rng_py"]


