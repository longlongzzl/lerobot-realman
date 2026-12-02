"""Verbatim selections from the SHA-256 verified V12 source. See build_core.py."""
from typing import Any, Dict
import numpy as np
import torch

HANGER_BOUNDS_MIN_MM = np.array(
    [-84.86815, 45.58777, 0.0], dtype=np.float32
)

HANGER_BOUNDS_MAX_MM = np.array(
    [344.67664, 224.63892, 10.00174], dtype=np.float32
)

HOOK_SEAT_LOCAL = np.array([-0.0385, 0.003, 0.0], dtype=np.float32)

HANGER_HALF_EXTENTS = (
    HANGER_BOUNDS_MAX_MM - HANGER_BOUNDS_MIN_MM
) * 0.0005

HANGER_HOOK_QUERY_LOCAL = np.array([0.0, 0.072, 0.0], dtype=np.float32)

HANGER_GRASP_QUERY_LOCALS = np.array(
    [
        [0.045, -0.021553, 0.005],
        [0.075, -0.033177, 0.005],
        [0.105, -0.044253, 0.005],
        [0.135, -0.055329, 0.005],
        [0.165, -0.066404, 0.005],
        [-0.045, -0.021555, 0.005],
        [-0.075, -0.033178, 0.005],
        [-0.105, -0.044251, 0.005],
        [-0.135, -0.055324, 0.005],
        [-0.165, -0.066397, 0.005],
    ],
    dtype=np.float32,
)

HANGER_GRASP_TANGENT_LOCALS = np.array(
    [
        [0.92, -0.39, 0.0],
        [0.92, -0.39, 0.0],
        [0.92, -0.39, 0.0],
        [0.92, -0.39, 0.0],
        [0.92, -0.39, 0.0],
        [0.92, 0.39, 0.0],
        [0.92, 0.39, 0.0],
        [0.92, 0.39, 0.0],
        [0.92, 0.39, 0.0],
        [0.92, 0.39, 0.0],
    ],
    dtype=np.float32,
)

HANGER_GRASP_TANGENT_LOCALS /= np.linalg.norm(
    HANGER_GRASP_TANGENT_LOCALS, axis=1, keepdims=True
)

HANGER_PAD_CENTER_Z_OFFSET = 0.004

GRIPPER_PAD_CENTER_Z_ABOVE_TCP = 0.003485

HANGER_TCP_PREGRASP_Z_OFFSET = (
    HANGER_PAD_CENTER_Z_OFFSET - GRIPPER_PAD_CENTER_Z_ABOVE_TCP
)

GRIPPER_OPEN_WIDTH = 0.1010

GRIPPER_CLOSED_WIDTH = 0.0106

def _rotate_vectors(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate batched vectors by wxyz quaternions."""
    if v.ndim == 1:
        v = v.unsqueeze(0).expand(q.shape[0], -1)
    q_vec = q[..., 1:4]
    q_w = q[..., 0:1]
    uv = torch.cross(q_vec, v, dim=-1)
    uuv = torch.cross(q_vec, uv, dim=-1)
    return v + 2.0 * (q_w * uv + uuv)


class V12:
    def _after_control_step(self):
        metrics = self._compute_hang_metrics()
        self._has_been_grasped |= metrics["is_grasped"]
        stable_now = (
            metrics["hanging_candidate"]
            & metrics["hanger_static"]
            & (~metrics["is_grasped"])
        )
        self._stable_hang_steps = torch.where(
            stable_now,
            torch.clamp(self._stable_hang_steps + 1, max=10),
            torch.zeros_like(self._stable_hang_steps),
        )

    def _world_point_from_actor(
        self, actor, local_point: np.ndarray
    ) -> torch.Tensor:
        local = torch.tensor(
            local_point, device=self.device, dtype=torch.float32
        )
        return actor.pose.p + _rotate_vectors(actor.pose.q, local)

    def _compute_hang_metrics(self) -> Dict[str, torch.Tensor]:
        is_grasped = self.agent.is_grasping(self.hanger)
        grasp_candidates = torch.stack(
            [
                self._world_point_from_actor(self.hanger, local_point)
                for local_point in HANGER_GRASP_QUERY_LOCALS
            ],
            dim=1,
        )
        pad_target_offset = torch.tensor(
            [0.0, 0.0, HANGER_PAD_CENTER_Z_OFFSET],
            device=self.device,
            dtype=torch.float32,
        )
        tcp_target_offset = torch.tensor(
            [0.0, 0.0, HANGER_TCP_PREGRASP_Z_OFFSET],
            device=self.device,
            dtype=torch.float32,
        )
        pad_target_candidates = (
            grasp_candidates + pad_target_offset[None, None, :]
        )
        tcp_pregrasp_candidates = (
            grasp_candidates + tcp_target_offset[None, None, :]
        )
        grasp_candidate_distances = torch.linalg.norm(
            tcp_pregrasp_candidates
            - self.agent.tcp_pos[:, None, :],
            dim=-1,
        )
        grasp_candidate_index = torch.argmin(
            grasp_candidate_distances, dim=1
        )
        env_index = torch.arange(self.num_envs, device=self.device)
        hanger_grasp_pos = grasp_candidates[
            env_index, grasp_candidate_index
        ]
        hanger_pregrasp_pos = tcp_pregrasp_candidates[
            env_index, grasp_candidate_index
        ]
        hanger_pad_target_pos = pad_target_candidates[
            env_index, grasp_candidate_index
        ]
        hanger_hook_pos = self._world_point_from_actor(
            self.hanger, HANGER_HOOK_QUERY_LOCAL
        )
        hook_seat_pos = self._world_point_from_actor(
            self.hook, HOOK_SEAT_LOCAL
        )
        hook_distance = torch.linalg.norm(
            hanger_hook_pos - hook_seat_pos, dim=-1
        )
        tcp_to_grasp_dist = grasp_candidate_distances[
            env_index, grasp_candidate_index
        ]

        tcp_approach_axis = _rotate_vectors(
            self.agent.tcp_pose.q,
            torch.tensor([0.0, 0.0, 1.0], device=self.device),
        )
        tcp_bar_axis = _rotate_vectors(
            self.agent.tcp_pose.q,
            torch.tensor([1.0, 0.0, 0.0], device=self.device),
        )
        grasp_tangent_candidates = torch.stack(
            [
                _rotate_vectors(
                    self.hanger.pose.q,
                    torch.tensor(
                        local_tangent,
                        device=self.device,
                        dtype=torch.float32,
                    ),
                )
                for local_tangent in HANGER_GRASP_TANGENT_LOCALS
            ],
            dim=1,
        )
        hanger_grasp_tangent = grasp_tangent_candidates[
            env_index, grasp_candidate_index
        ]

        left_finger_force_vec = self.scene.get_pairwise_contact_forces(
            self.agent.finger1_link, self.hanger
        )
        right_finger_force_vec = self.scene.get_pairwise_contact_forces(
            self.agent.finger2_link, self.hanger
        )
        left_finger_contact_force = torch.linalg.norm(
            left_finger_force_vec, dim=-1
        )
        right_finger_contact_force = torch.linalg.norm(
            right_finger_force_vec, dim=-1
        )
        # Smooth partial-contact signals bridge the gap between reaching and
        # the stricter two-finger is_grasping() predicate (>=0.5 N per side).
        left_finger_contact_score = torch.tanh(
            left_finger_contact_force / 0.5
        )
        right_finger_contact_score = torch.tanh(
            right_finger_contact_force / 0.5
        )
        gripper_width = torch.linalg.norm(
            self.agent.finger1_pad.pose.p
            - self.agent.finger2_pad.pose.p,
            dim=-1,
        )
        finger_center = 0.5 * (
            self.agent.finger1_pad.pose.p
            + self.agent.finger2_pad.pose.p
        )
        finger_center_to_grasp_dist = torch.linalg.norm(
            finger_center - hanger_pad_target_pos,
            dim=-1,
        )
        left_pad_to_grasp_dist = torch.linalg.norm(
            self.agent.finger1_pad.pose.p - hanger_pad_target_pos,
            dim=-1,
        )
        right_pad_to_grasp_dist = torch.linalg.norm(
            self.agent.finger2_pad.pose.p - hanger_pad_target_pos,
            dim=-1,
        )
        finger_grasp_imbalance = torch.abs(
            left_pad_to_grasp_dist - right_pad_to_grasp_dist
        )
        gripper_close_progress = torch.clamp(
            (GRIPPER_OPEN_WIDTH - gripper_width)
            / (GRIPPER_OPEN_WIDTH - GRIPPER_CLOSED_WIDTH),
            min=0.0,
            max=1.0,
        )
        # TCP local +Z points downward in the validated RM75 grasp pose.
        # Using abs() here previously rewarded an upside-down gripper equally.
        grasp_top_down_score = (-tcp_approach_axis[:, 2]).clamp(0.0, 1.0)
        grasp_axis_alignment = torch.abs(
            torch.sum(tcp_bar_axis * hanger_grasp_tangent, dim=-1)
        ).clamp(0.0, 1.0)
        pregrasp_alignment = (
            grasp_top_down_score * grasp_axis_alignment
        )

        hanger_local_y = torch.tensor(
            [0.0, 1.0, 0.0], device=self.device
        )
        hanger_local_z = torch.tensor(
            [0.0, 0.0, 1.0], device=self.device
        )
        board_front_normal = torch.tensor(
            [-1.0, 0.0, 0.0], device=self.device
        )
        hanger_up_axis = _rotate_vectors(
            self.hanger.pose.q, hanger_local_y
        )
        hanger_plane_normal = _rotate_vectors(
            self.hanger.pose.q, hanger_local_z
        )
        board_normal_world = _rotate_vectors(
            self.pegboard.pose.q, board_front_normal
        )
        upright_score = hanger_up_axis[:, 2].clamp(-1.0, 1.0)
        plane_alignment = torch.abs(
            torch.sum(hanger_plane_normal * board_normal_world, dim=-1)
        ).clamp(0.0, 1.0)

        hook_contact_force_vec = self.scene.get_pairwise_contact_forces(
            self.hanger, self.hook
        )
        hook_contact_force = torch.linalg.norm(
            hook_contact_force_vec, dim=-1
        )
        hook_contact = hook_contact_force >= 0.02

        table_contact_force_vec = self.scene.get_pairwise_contact_forces(
            self.hanger, self.table_scene.table
        )
        table_contact_force = torch.linalg.norm(
            table_contact_force_vec, dim=-1
        )
        hanger_touching_table = table_contact_force >= 0.02
        left_gripper_table_force = torch.linalg.norm(
            self.scene.get_pairwise_contact_forces(
                self.agent.finger1_link, self.table_scene.table
            ),
            dim=-1,
        )
        right_gripper_table_force = torch.linalg.norm(
            self.scene.get_pairwise_contact_forces(
                self.agent.finger2_link, self.table_scene.table
            ),
            dim=-1,
        )
        gripper_table_contact_force = (
            left_gripper_table_force + right_gripper_table_force
        )
        gripper_touching_table = (
            gripper_table_contact_force >= 5.0
        )

        local_axes = []
        for axis in (
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ):
            local_axes.append(
                _rotate_vectors(
                    self.hanger.pose.q,
                    torch.tensor(axis, device=self.device),
                )
            )
        world_z_extent = (
            local_axes[0][:, 2].abs() * float(HANGER_HALF_EXTENTS[0])
            + local_axes[1][:, 2].abs() * float(HANGER_HALF_EXTENTS[1])
            + local_axes[2][:, 2].abs() * float(HANGER_HALF_EXTENTS[2])
        )
        hanger_bottom_z = self.hanger.pose.p[:, 2] - world_z_extent

        hanger_linear_speed = torch.linalg.norm(
            self.hanger.linear_velocity, dim=-1
        )
        hanger_angular_speed = torch.linalg.norm(
            self.hanger.angular_velocity, dim=-1
        )
        hanger_static = (
            (hanger_linear_speed < 0.03)
            & (hanger_angular_speed < 0.5)
        )

        inserted_geometry = (
            (hook_distance < 0.025)
            & (upright_score > 0.55)
            & (plane_alignment > 0.55)
        )
        hanging_candidate = (
            inserted_geometry
            & hook_contact
            & (~hanger_touching_table)
            & (hanger_bottom_z > 0.01)
        )

        tcp_to_hanger_dist = torch.linalg.norm(
            self.hanger.pose.p - self.agent.tcp_pos, dim=-1
        )
        # Measure lift from the lowest point of the oriented hanger, not its
        # centre of mass.  A tilted hanger can raise its centre while its
        # lower shoulder is still on the table; using the COM here rewarded
        # that table-supported rotation as if it were a real pick-up.
        hanger_lift_height = torch.clamp(
            hanger_bottom_z - 0.001,
            min=0.0,
        )

        return {
            "is_grasped": is_grasped,
            "hanger_grasp_pos": hanger_grasp_pos,
            "hanger_pregrasp_pos": hanger_pregrasp_pos,
            "hanger_pad_target_pos": hanger_pad_target_pos,
            "grasp_candidate_index": grasp_candidate_index,
            "tcp_to_grasp_dist": tcp_to_grasp_dist,
            "grasp_top_down_score": grasp_top_down_score,
            "grasp_axis_alignment": grasp_axis_alignment,
            "pregrasp_alignment": pregrasp_alignment,
            "left_finger_contact_force": left_finger_contact_force,
            "right_finger_contact_force": right_finger_contact_force,
            "left_finger_contact_score": left_finger_contact_score,
            "right_finger_contact_score": right_finger_contact_score,
            "gripper_width": gripper_width,
            "gripper_close_progress": gripper_close_progress,
            "finger_center_to_grasp_dist": finger_center_to_grasp_dist,
            "finger_grasp_imbalance": finger_grasp_imbalance,
            "hanger_hook_pos": hanger_hook_pos,
            "hook_seat_pos": hook_seat_pos,
            "hook_distance": hook_distance,
            "upright_score": upright_score,
            "plane_alignment": plane_alignment,
            "hook_contact_force": hook_contact_force,
            "hook_contact": hook_contact,
            "table_contact_force": table_contact_force,
            "hanger_touching_table": hanger_touching_table,
            "gripper_table_contact_force": gripper_table_contact_force,
            "gripper_touching_table": gripper_touching_table,
            "hanger_bottom_z": hanger_bottom_z,
            "hanger_linear_speed": hanger_linear_speed,
            "hanger_angular_speed": hanger_angular_speed,
            "hanger_static": hanger_static,
            "inserted_geometry": inserted_geometry,
            "hanging_candidate": hanging_candidate,
            "tcp_to_hanger_dist": tcp_to_hanger_dist,
            "hanger_lift_height": hanger_lift_height,
        }

    def evaluate(self):
        info = self._compute_hang_metrics()
        success = self._stable_hang_steps >= 10
        info.update(
            stable_hang_steps=self._stable_hang_steps.clone(),
            has_been_grasped=self._has_been_grasped.clone(),
            success=success,
        )
        return info

    def compute_dense_reward(
        self, obs: Any, action: torch.Tensor, info: Dict
    ):
        # PickCube-style Stage 1: approach a real shoulder and form a balanced
        # two-finger grasp.  Approaching alone is intentionally weak; it must
        # not be more profitable than making contact and lifting.
        reaching_reward = 1.0 - torch.tanh(
            8.0 * info["tcp_to_grasp_dist"]
        )
        alignment_gate = torch.clamp(
            (0.12 - info["tcp_to_grasp_dist"]) / 0.08,
            min=0.0,
            max=1.0,
        )
        close_gate = alignment_gate
        close_command = torch.clamp(
            action[:, -1], min=0.0, max=1.0
        )
        open_command = torch.clamp(
            -action[:, -1], min=0.0, max=1.0
        )
        # A thin hanger must be centred between both pads before closing.
        # This is the analogue of PickCube's TCP-to-object distance, augmented
        # with a left/right balance term so one-finger pushing is not rewarded.
        centered_score = (
            1.0
            - torch.tanh(
                12.0 * info["finger_center_to_grasp_dist"]
            )
        ) * (
            1.0
            - torch.tanh(
                35.0 * info["finger_grasp_imbalance"]
            )
        )
        # Exact alignment/centring must improve a close command, not gate it
        # out completely.  V9 multiplied both near-zero scores and therefore
        # gave random closing exploration almost no learning signal.
        close_centering_score = 0.20 + 0.80 * centered_score
        close_alignment_score = (
            0.25 + 0.75 * info["pregrasp_alignment"]
        )
        remaining_close_travel = (
            1.0 - info["gripper_close_progress"]
        )
        pregrasp_close_reward = (
            close_gate
            * close_centering_score
            * close_alignment_score
            * close_command
            * remaining_close_travel
        )
        close_progress_reward = (
            close_gate
            * close_centering_score
            * close_alignment_score
            * info["gripper_close_progress"]
        )

        left_contact_score = info["left_finger_contact_score"]
        right_contact_score = info["right_finger_contact_score"]
        balanced_contact_score = torch.minimum(
            left_contact_score, right_contact_score
        )
        single_contact_score = (
            torch.maximum(left_contact_score, right_contact_score)
            - balanced_contact_score
        )
        reward = (
            0.30 * reaching_reward
            + 0.20
            * alignment_gate
            * info["pregrasp_alignment"]
            + 2.00 * pregrasp_close_reward
            + 0.75 * close_progress_reward
            + 0.25 * single_contact_score
            + 2.00 * balanced_contact_score
        )
        # Before a grasp, negative gripper action only re-opens the fingers.
        # Penalising it near the object gives the actor a direct, signed signal
        # instead of relying on the sparse is_grasped transition.
        reward -= (
            0.50
            * close_gate
            * close_centering_score
            * open_command
            * (1.0 - balanced_contact_score)
        )

        # A fully closed empty gripper is a dead end.  The old distance-based
        # width reward paid this state continuously and produced the observed
        # hover/close shortcut.
        empty_close = torch.relu(
            (info["gripper_close_progress"] - 0.85) / 0.15
        ) * (1.0 - balanced_contact_score)
        reward -= (
            0.75 * close_gate * centered_score * empty_close
        )
        # PickCube-style Stage 2: a true grasp switches to a higher reward
        # layer.  Leaving the table and passing lift milestones are the main
        # objectives; transport and orientation unlock only after lifting.
        lift_progress = torch.clamp(
            info["hanger_lift_height"] / 0.08, min=0.0, max=1.0
        )
        hanger_off_table = (
            (~info["hanger_touching_table"])
            & (info["hanger_lift_height"] > 0.005)
        )
        lift_milestones = (
            (hanger_off_table & (info["hanger_lift_height"] > 0.01)).float()
            + (
                hanger_off_table
                & (info["hanger_lift_height"] > 0.03)
            ).float()
            + (
                hanger_off_table
                & (info["hanger_lift_height"] > 0.06)
            ).float()
        )
        hook_approach = 1.0 - torch.tanh(
            10.0 * info["hook_distance"]
        )
        orientation_reward = (
            info["upright_score"].clamp(min=0.0)
            * info["plane_alignment"]
        )
        transport_gate = (
            hanger_off_table.float() * lift_progress
        )
        grasp_stage_reward = (
            3.5
            + 1.0 * hanger_off_table.float()
            + 2.0 * lift_progress
            + 0.5 * lift_milestones
            + 1.25 * transport_gate * hook_approach
            + 0.50 * transport_gate * orientation_reward
        )
        # A two-sided contact while the hanger is still supported by the
        # table is not a completed grasp.  Without this term, the 3.5-point
        # grasp-stage baseline created a stable "pinch and hold on the table"
        # shortcut, so the policy had little reason to lift.
        grasp_stage_reward -= (
            1.5 * info["hanger_touching_table"].float()
        )
        reward = torch.where(
            info["is_grasped"],
            grasp_stage_reward,
            reward,
        )

        # Stage 3: arbitrary impacts no longer earn contact reward.  Contact
        # counts only when the queried hanger hook is already near the seat.
        valid_hook_contact = (
            info["hook_contact"] & (info["hook_distance"] < 0.05)
        )
        reward += 0.25 * info["inserted_geometry"].float()
        reward += 0.25 * valid_hook_contact.float()

        # Once the hanger is geometrically inserted and supported by the hook,
        # explicitly reward the negative gripper action that begins releasing
        # it.  Waiting for is_grasped to become false made release too sparse.
        release_ready = (
            info["is_grasped"]
            & info["inserted_geometry"]
            & info["hook_contact"]
        )
        reward += (
            0.25 * release_ready.float() * open_command
        )

        # Stage 4: releasing a valid hanging candidate must be worth more than
        # continuing to hold it.  Stability then grows monotonically to 10.
        released_hanging = (
            info["hanging_candidate"] & (~info["is_grasped"])
        )
        release_stage_reward = (
            10.8
            + (self._stable_hang_steps.float() / 10.0)
        )
        reward = torch.where(
            released_hanging,
            torch.maximum(reward, release_stage_reward),
            reward,
        )

        # Once the hanger has been picked up, dropping it back onto the table
        # is undesirable.  Initial tabletop contact is not penalized.
        dropped_after_grasp = (
            self._has_been_grasped
            & info["hanger_touching_table"]
            & (~info["is_grasped"])
        )
        reward -= 3.0 * dropped_after_grasp.float()
        # A flat 10 mm hanger must be pinched near its upper side wall.  Table
        # contact is neither a valid pregrasp nor useful support and was the
        # dominant V8 shortcut before the raised pregrasp target was added.
        reward -= 2.0 * info["gripper_touching_table"].float()
        reward[info["success"]] = 12.0
        return reward

    def compute_normalized_dense_reward(
        self, obs: Any, action: torch.Tensor, info: Dict
    ):
        return self.compute_dense_reward(obs, action, info) / 12.0
