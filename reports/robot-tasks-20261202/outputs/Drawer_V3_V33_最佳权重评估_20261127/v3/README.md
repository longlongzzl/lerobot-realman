# RM75 upper-drawer task V1

This task uses the supplied printed drawer meshes. The cabinet, both drawers,
and upper drawer are white; the separately segmented handle is black.

## Task geometry

- Fixed cabinet and fixed closed lower drawer.
- Upper drawer is a prismatic articulation with local `+Y` pull direction.
- Mechanical travel: 80 mm; success: currently grasping the handle at 60 mm.
- The supplied handle and its 31.5 mm mounting spacing are preserved.
- Dynamic drawer collision uses five primitive wall/bottom shapes; the visual
  mesh retains the exact printed geometry and handle holes.

## Vision

Exactly two ordered ROI labels are registered: `gripper`, `handle`. The upper
drawer body and cabinet never enter the handle ROI.

## Randomization

- Cabinet centre: `(0.22, 0.22)` m, shifted 1 cm toward the robot/image centre
  to keep the far `+85 deg` cases inside the calibrated camera frame.
- XY half range: `(0.050, 0.050)` m, wider than OpenDoor/CoatHanger.
- Cabinet yaw covers a full 90-degree sector from `-5 deg` to `+85 deg`
  relative to the robot-facing pose. This is represented as a `+40 deg`
  camera-side bias with an additional `+/-45 deg` uniform perturbation. The
  lower bound avoids the measured self-occlusion region below about `-7 deg`.
- The confirmed print-ready handle has 23.9 mm total standoff, giving roughly
  18 mm of insertion clearance behind the grip bar.
- Existing camera, lighting, table texture and background randomization remain.

## Server layout

- Environment and `drawer_asset/` go beside `RM75_open_door.py` in ManiSkill.
- `ppo_rgb_drawer.py` and `train_ppo_rgb_drawer.py` go in `lerobot_sim2real/rl/`.
- `smoke_drawer.py` may remain in a staging directory.

No training is started by the smoke test.
