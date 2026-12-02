from types import SimpleNamespace as Namespace
import json

import torch

from model_runtime import load_model_source


torch.set_num_threads(2)
device = torch.device("cpu")
batch = 8
obs = {
    "state": torch.zeros(batch, 23),
    "rgb_0": torch.zeros(batch, 128, 128, 3, dtype=torch.uint8),
}
env = Namespace(unwrapped=Namespace(single_action_space=Namespace(shape=(8,))))
model = load_model_source().Agent(
    "softmax",
    0.2,
    env,
    obs,
    "4",
    10,
    5,
    device,
    0,
    30,
    1,
    1,
    critic_use_pi=1,
    roi_keys=("gripper", "cube_a", "cube_b", "cube_c"),
).eval()

assert model.uses_named_camera_boxes
assert model.uses_phase_handoff
assert model.phase_to_actor.shape == (model.actor_mean[0].out_features, 1)
assert torch.count_nonzero(model.phase_to_actor) == 0

private0 = torch.zeros(batch, 30)
private1 = private0.clone()
private1[:, 28] = 1.0
with torch.no_grad():
    action0 = model.get_action(obs, private0, deterministic=True)
    action1 = model.get_action(obs, private1, deterministic=True)
    assert torch.equal(action0, action1)
    model.phase_to_actor.fill_(0.01)
    changed0 = model.get_action(obs, private0, deterministic=True)
    changed1 = model.get_action(obs, private1, deterministic=True)
    assert torch.isfinite(changed0).all() and torch.isfinite(changed1).all()
    assert not torch.equal(changed0, changed1)
    model.phase_to_actor.zero_()

model.zero_grad(set_to_none=True)
fixed_action = torch.zeros(batch, 8)
_, log_prob, _, _, _, _ = model.get_action_and_value(
    obs, action=fixed_action, private_obs=private1, alpha=0.0
)
loss = log_prob.mean()
loss.backward()
phase_grad = model.phase_to_actor.grad
assert phase_grad is not None and torch.isfinite(phase_grad).all()
assert float(phase_grad.norm()) > 1e-8

print(
    json.dumps(
        {
            "passed": True,
            "cpu_only": True,
            "CPU_only": True,
            "fresh_phase_parameter": list(model.phase_to_actor.shape),
            "initial_phase_zero_preserves_action": True,
            "phase_changes_actor_mean": True,
            "phase_gradient_finite": True,
            "phase_gradient_norm": float(phase_grad.norm()),
            "critic_private_shape": list(private1.shape),
            "physics_changed": False,
            "reward_changed": False,
            "visual_randomization_changed": False,
            "training_steps": 0,
        }
    )
)
