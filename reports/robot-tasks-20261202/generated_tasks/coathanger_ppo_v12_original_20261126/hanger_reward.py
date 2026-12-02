"""V12 reward with its original measurement frame and private episode counters."""
import hashlib
import json
from pathlib import Path
import weakref
import torch
from v12_reward_core import V12

REVISION = "hanger-ppo-v12-original-realview-r1"
REAL_CAMERA = {
    "pos": [0.7035496563941342, -0.3293347125034253, 0.483487136398154],
    "target": [-0.62, 0.415, -0.205],
    "fov": 0.7557,
}


def check_camera(settings):
    if any(settings.get(k) != v for k, v in REAL_CAMERA.items()):
        raise ValueError("Hanger PPO requires the V50 deployment nominal camera")


class RewardState(V12):
    def __init__(self, env):
        self._live = weakref.proxy(env)
        self._has_been_grasped = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._stable_hang_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.metrics = None

    def __getattr__(self, name):
        return getattr(self._live, name)

    def reset(self, env_idx):
        self._has_been_grasped[env_idx] = False
        self._stable_hang_steps[env_idx] = 0
        self.metrics = None

    def _compute_hang_metrics(self):
        if self.metrics is None:
            self.metrics = super()._compute_hang_metrics()
        return self.metrics

    def after_step(self):
        self.metrics = None
        super()._after_control_step()


def install(cls):
    if cls.__dict__.get("_hanger_reward_revision") == REVISION:
        return
    native_init, native_after = cls._initialize_episode, cls._after_control_step

    def initialize(self, env_idx, options):
        native_init(self, env_idx, options)
        if not hasattr(self, "_historical_reward"):
            self._historical_reward = RewardState(self)
        self._historical_reward.reset(env_idx)

        if self.num_envs in (4, 32):
            if not hasattr(self, "_eval_grasp_lift"):
                self._eval_grasp_lift = torch.zeros((3, self.num_envs), dtype=torch.bool, device=self.device)
            self._eval_grasp_lift[:, env_idx] = False

    def after(self):
        native_after(self)
        self._historical_reward.after_step()

    native_receipt_written = False

    def dense(self, obs, action, info):
        nonlocal native_receipt_written
        state = self._historical_reward
        historical = state.evaluate()
        score = state.compute_dense_reward(obs, action, historical)
        if not native_receipt_written and self.num_envs == 128:
            assert self.reward_mode == "normalized_dense" and torch.isfinite(score).all()
            base = Path(__file__).parent
            record = dict(revision=REVISION, effective_mode=self.reward_mode, lanes=self.num_envs,
                          normalized_divisor=12., training_seed=2, raw_mean=float(score.mean()),
                          core_sha256=hashlib.sha256((base / "v12_reward_core.py").read_bytes()).hexdigest(),
                          adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
            (base / "NATIVE_V12.json").write_text(json.dumps(record, indent=2))
            native_receipt_written = True
        info["v12_reward_success"] = historical["success"]
        info["v12_raw_reward"] = score
        return score

    if hasattr(cls, "step"):
        native_step = cls.step

        def step(self, action, *args, **kwargs):
            result = native_step(self, action, *args, **kwargs)
            if self.num_envs in (4, 32):
                info = result[-1]
                grasp = info["is_grasped"]
                clear = grasp & ~info["hanger_touching_table"]
                height = info["hanger_lift_height"]
                counts = self._eval_grasp_lift
                counts[0] |= grasp
                counts[1] |= clear & (height > .005)
                counts[2] |= clear & (height > .03)
                # Current protocol evaluates complete, synchronized 200-step episodes.
                if int(info["elapsed_steps"][0]) == 200:
                    assert bool((info["elapsed_steps"] == 200).all())
                    values = counts.sum(dim=1).tolist()
                    record = dict(episodes=self.num_envs, ever_grasped=values[0],
                                  ever_held_clear_5mm=values[1], ever_held_clear_3cm=values[2],
                                  final_success=int(info["success"].sum()))
                    with (Path(__file__).parent / "GRASP_LIFT_EVAL.jsonl").open("a") as stream:
                        stream.write(json.dumps(record) + "\n")
            return result
        cls.step = step

    cls._initialize_episode = initialize
    cls._after_control_step = after
    cls.compute_dense_reward = dense
    # The original normalized method calls self.compute_dense_reward and divides by 12.
    cls.compute_normalized_dense_reward = V12.compute_normalized_dense_reward
    cls._hanger_reward_revision = REVISION
