"""Small, non-training runtime audit for the 7001 ManiSkill environment."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from PIL import Image

try:
    from mani_skill.envs.tasks.digital_twins.so101_arm_with_two_cameras import RM75_open_upper_drawer  # noqa: F401
except ImportError:
    candidate = Path(os.environ.get("DRAWER_STAGE_DIR", Path(__file__).resolve().parent)) / "RM75_open_upper_drawer.py"
    spec = importlib.util.spec_from_file_location("RM75_open_upper_drawer_stage", candidate)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def main():
    randomize = os.environ.get("DRAWER_DOMAIN_RANDOMIZATION", "0") == "1"
    num_envs = int(os.environ.get("DRAWER_NUM_ENVS", "4"))
    config_path = Path(
        os.environ.get(
            "DRAWER_ENV_CONFIG",
            Path(__file__).resolve().parent / "drawer_env_config.json",
        )
    )
    runtime_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if os.environ.get("DRAWER_SKIP_BACKGROUND", "0") == "1":
        runtime_cfg.pop("background_images_dir", None)
        runtime_cfg.pop("greenscreen_overlay_path", None)
        runtime_cfg["domain_randomization_config"][
            "use_background_randomlization"
        ] = False
    env = gym.make(
        "RM75OpenUpperDrawer-v1",
        num_envs=num_envs,
        obs_mode="rgb+segmentation",
        reward_mode="normalized_dense",
        control_mode="pd_joint_target_delta_pos",
        render_mode="all",
        reconfiguration_freq=0,
        domain_randomization=randomize,
        **runtime_cfg,
    )
    obs, info = env.reset(seed=7)
    base = env.unwrapped
    assert tuple(base._roi_registry) == ("gripper", "handle"), base._roi_registry
    assert base.upper_drawer_link is not None
    assert base.lower_drawer_link is not None
    assert base.frame_link is not None
    assert base.handle_link is not None
    assert base._drawer_joint_index() == 0
    assert torch.allclose(
        info["drawer_extension"], torch.zeros(num_envs, device=base.device)
    )
    if randomize:
        xy = base.door.pose.p[:, :2]
        center = torch.tensor([0.22, 0.22], device=base.device)
        assert torch.all(torch.abs(xy - center) <= 0.050001), xy
        assert torch.any(torch.abs(xy - xy[0]) > 1e-5), xy
        quat = base.door.pose.q
        yaw = torch.atan2(
            2 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
            1 - 2 * (quat[:, 2].square() + quat[:, 3].square()),
        )
        toward_robot = torch.atan2(-xy[:, 1], -xy[:, 0])
        robot_facing_yaw = toward_robot - np.pi / 2
        relative_yaw = torch.atan2(
            torch.sin(yaw - robot_facing_yaw),
            torch.cos(yaw - robot_facing_yaw),
        )
        assert torch.all(relative_yaw >= np.deg2rad(-5.001)), relative_yaw
        assert torch.all(relative_yaw <= np.deg2rad(85.001)), relative_yaw
        relative_yaw_range_deg = [
            float(torch.rad2deg(relative_yaw).min().item()),
            float(torch.rad2deg(relative_yaw).max().item()),
        ]
    else:
        relative_yaw_range_deg = None
    min_handle_area = None
    for cam in obs["sensor_data"].values():
        assert set(cam["roi_bboxes"]) == {"gripper", "handle"}
        handle_bbox = cam["roi_bboxes"]["handle"]
        handle_area = (handle_bbox[:, 2] - handle_bbox[:, 0]) * (
            handle_bbox[:, 3] - handle_bbox[:, 1]
        )
        height, width = cam["rgb"].shape[-3:-1]
        actor_seg = cam["segmentation"][..., 0]
        handle_ids = base._segmentation_ids_by_roi["handle"].to(actor_seg.device)
        handle_mask = torch.isin(actor_seg, handle_ids)
        handle_pixels = handle_mask.flatten(1).sum(1)
        mask_touches_edge = (
            handle_mask[:, 0, :].any(1)
            | handle_mask[:, -1, :].any(1)
            | handle_mask[:, :, 0].any(1)
            | handle_mask[:, :, -1].any(1)
        )
        missing_or_clipped = (handle_pixels == 0) | mask_touches_edge
        if torch.any(missing_or_clipped) and relative_yaw_range_deg is not None:
            print(
                "INVISIBLE_HANDLE_SAMPLES",
                {
                    "relative_yaw_deg": torch.rad2deg(relative_yaw[missing_or_clipped]).detach().cpu().tolist(),
                    "cabinet_xy": xy[missing_or_clipped].detach().cpu().tolist(),
                    "handle_pixels": handle_pixels[missing_or_clipped].detach().cpu().tolist(),
                },
                flush=True,
            )
        assert torch.all(handle_pixels > 0), handle_pixels
        assert not torch.any(mask_touches_edge), handle_bbox
        area_min = float(handle_area.min().item())
        min_handle_area = area_min if min_handle_area is None else min(min_handle_area, area_min)

    # Opening the slider by itself must not count as success: the policy has
    # to be holding the black handle at the success threshold.
    opened_qpos = base.door.get_qpos().clone()
    opened_qpos[:, base._drawer_joint_index()] = base.drawer_open_threshold + 0.005
    base.door.set_qpos(opened_qpos)
    opened_info = base.evaluate()
    assert not torch.any(opened_info["is_grasped"])
    assert not torch.any(opened_info["success"])
    obs, info = env.reset(seed=7)
    screenshot_path = os.environ.get("DRAWER_SCREENSHOT")
    if screenshot_path:
        camera_data = next(iter(obs["sensor_data"].values()))
        rgb = camera_data["rgb"][0].detach().cpu().numpy()
        if np.issubdtype(rgb.dtype, np.floating):
            rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(rgb).save(screenshot_path)
    action = torch.zeros((num_envs, env.action_space.shape[-1]), device=base.device)
    for _ in range(3):
        obs, reward, terminated, truncated, info = env.step(action)
        assert torch.isfinite(reward).all()
    print(
        "SMOKE_OK",
        {
            "roi_keys": tuple(base._roi_registry),
            "randomized": randomize,
            "num_envs": num_envs,
            "relative_yaw_range_deg": relative_yaw_range_deg,
            "min_handle_roi_area_px": min_handle_area,
            "drawer_extension": info["drawer_extension"].detach().cpu().tolist(),
            "handle_pos": info["handle_pos"][0].detach().cpu().tolist(),
            "reward": reward.detach().cpu().tolist(),
        },
    )
    env.close()
    # This deployed SAPIEN build can segfault while destructing Vulkan globals
    # after a clean env.close().  Exit immediately so CI reflects test status.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
