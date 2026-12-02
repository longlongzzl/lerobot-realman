"""Check candidate bindings and reward/termination arithmetic on CPU."""
import importlib
import json
from pathlib import Path
import sys
import tarfile
import tempfile

import torch


def verify(temp):
    sys.path.insert(0, str(temp))
    home = importlib.import_module("episode_home")
    patch = importlib.import_module("task_patch")
    path = temp / "inputs/placed_bank.pt"
    bank = torch.load(path, map_location="cpu", weights_only=False)
    target = home.read_placed_home(path, bank, "cpu")
    assert len(target) == 219 and torch.linalg.vector_norm(bank["arm"] - target, dim=-1).min() > .35

    class Fixture:
        def __init__(self):
            self.device = "cpu"
            self.num_envs = 2
            self.agent = type("Agent", (), {})()
            self.agent.robot = self
            self.qpos = torch.zeros(2, 13)
            self.qvel = torch.zeros_like(self.qpos)
            self.elapsed_steps = torch.zeros(2, dtype=torch.long)
            self.stable = torch.tensor([True, False])
            self.new_qpos = self.qpos.clone()
            self.new_qpos[0, :7] = .04
            self.new_qpos[1, :7] = -.02

        def get_qpos(self):
            return self.qpos

        def get_qvel(self):
            return self.qvel

        def _get_arm_target_qpos(self):
            return self.qpos[:, :7]

        def _initialize_episode(self, idx, options):
            self.qpos[idx] = self.new_qpos[idx]

        def reset(self):
            self._initialize_episode(torch.arange(2), {})

        def evaluate(self):
            z = torch.zeros(2, dtype=torch.bool)
            return dict(placed_after_release=self.stable, cubeA_is_stable=self.stable,
                        success=z, touching_table=z, is_cubeA_grasped=z, release_ready=z)

        def _get_obs_extra(self, info):
            return dict(dist_to_rest_qpos=self.qpos[:, :7])

        def compute_dense_reward(self, obs, action, info):
            return torch.ones(2)

        def _compute_gripper_open_reward(self):
            return torch.ones(2)

    patch.install(Fixture, temp/"inputs/train_bank.pt")
    fixture = Fixture()
    fixture.reset()
    saved = fixture.qpos[:, :7].clone()
    fixture.qpos[:, 0] += .45
    fixture.elapsed_steps[:] = 1
    info = fixture.evaluate()
    torch.testing.assert_close(info["home_actual_max_abs"], torch.tensor([.45,.45]))
    torch.testing.assert_close(fixture._get_obs_extra(info)["dist_to_rest_qpos"], fixture.qpos[:, :7] - saved)
    torch.testing.assert_close(fixture.compute_dense_reward(None, None, info), torch.tensor([8-.45/7, 1.]))
    fixture.qpos[:, :7] = saved
    fixture.qvel[0, 0] = .21
    for tick in range(2, 13):
        fixture.elapsed_steps[:] = tick
        assert not bool(fixture.evaluate()["success"].any())
    fixture.qvel.zero_()
    for tick in range(13, 22):
        fixture.elapsed_steps[:] = tick
        assert not bool(fixture.evaluate()["success"].any())
    fixture.elapsed_steps[:] = 22
    assert fixture.evaluate()["success"].tolist() == [True, False]
    fixture.stable[0] = False
    fixture.elapsed_steps[:] = 23
    assert not bool(fixture.evaluate()["success"].any())
    print(json.dumps(dict(passed=True, paired_placement_rows=len(target), gate_test=True,
                          start_capture_and_observation=True, speed_and_hold_test=True,
                          new_simulator_controls=0, ppo_updates=0)))


if __name__ == "__main__":
    assert not torch.cuda.is_initialized()
    with tempfile.TemporaryDirectory(prefix="stack_home_cpu_") as name:
        temp=Path(name)
        with tarfile.open(fileobj=sys.stdin.buffer,mode="r|") as archive:
            wanted={"episode_home.py","task_patch.py","inputs/PLACED_HOME_TARGETS.json","inputs/placed_bank.pt"}
            for item in archive:
                if item.name in wanted:
                    out=temp/item.name
                    out.parent.mkdir(exist_ok=True)
                    out.write_bytes(archive.extractfile(item).read())
        verify(temp)
    assert not torch.cuda.is_initialized()
