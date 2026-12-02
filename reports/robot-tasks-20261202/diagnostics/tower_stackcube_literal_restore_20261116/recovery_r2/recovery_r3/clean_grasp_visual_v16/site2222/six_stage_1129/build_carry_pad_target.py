from pathlib import Path
h=Path(__file__).resolve().parent
w=h/'carry_pad_target_1201'
def change(filename,before,after):
    p=w/filename
    t=p.read_text('utf8')
    assert t.count(before)==1,(filename,before)
    p.write_text(t.replace(before,after),'utf8')
change('grasp_alignment.py','def closing_geometry(left, right, cube, half):','def closing_measurement(left, right, cube, half):')
change('grasp_alignment.py','    distance = ((ac+bc)*.5-center).norm(dim=-1)\n    return distance, can_close, centered','''    return (ac + bc) * .5, can_close, centered


def closing_geometry(left, right, cube, half):
    center, can_close, centered = closing_measurement(left, right, cube, half)
    return (center - cube[..., :3]).norm(dim=-1), can_close, centered''')
change('literal_two_placements.py','from grasp_alignment import closing_geometry, rotation','from grasp_alignment import closing_measurement, rotate, rotation')
change('literal_two_placements.py','        self.finished = torch.zeros_like(self.aligned)','''        self.grasp_offset = env.physical_a.pose.p.new_zeros(clock.shape[0], 3)
        self.finished = torch.zeros_like(self.aligned)''')
change('literal_two_placements.py','        self.potential[ids] = self.paid[ids] = self.last_opening[ids] = 0','''        self.potential[ids] = self.paid[ids] = self.last_opening[ids] = 0
        self.grasp_offset[ids] = 0''')
change('literal_two_placements.py','''        pick_distance, can_close, centered = closing_geometry(
            u.agent.finger1_link.pose.raw_pose, u.agent.finger2_link.pose.raw_pose, cube, half)''','''        left = u.agent.finger1_link.pose.raw_pose
        pad_center, can_close, centered = closing_measurement(
            left, u.agent.finger2_link.pose.raw_pose, cube, half)
        pick_distance = (pad_center - source).norm(dim=-1)''')
change('literal_two_placements.py','        carry_distance = torch.hypot(xy, z - clearance)\n','')
change('literal_two_placements.py','        opening = (openness >= .65)', '''        # Measure the offset once per actual grasp, in a frame that rotates
        # with the gripper. Regrasping samples a new offset for this lane only.
        axes = rotation(left[:, 3:])
        new_grasp = carry & ~self.carrying
        measured_offset = rotate(axes.transpose(-1, -2), pad_center - source)
        offset = torch.where(new_grasp[:, None], measured_offset, self.grasp_offset)
        place_pad = goal + rotate(axes, offset)
        carry_pad = place_pad.clone()
        carry_pad[:, 2] += clearance
        pad_error = (pad_center - carry_pad).norm(dim=-1)
        cube_error = torch.hypot(xy, z - clearance)
        carry_distance = torch.maximum(pad_error, cube_error)
        opening = (openness >= .65)''')
change('literal_two_placements.py','        self.carrying = torch.where(fresh, carry & ~handoff, self.carrying)','''        keep_offset = (carry & ~handoff)[:, None]
        self.grasp_offset = torch.where(fresh[:, None], torch.where(keep_offset, offset, 0.), self.grasp_offset)
        self.carrying = torch.where(fresh, carry & ~handoff, self.carrying)''')
change('literal_two_placements.py','            self.last_pair_rewards[key] = torch.where(fresh, value, self.last_pair_rewards.get(key, value))','''            self.last_pair_rewards[key] = torch.where(fresh, value, self.last_pair_rewards.get(key, value))
        for key, value in dict(pad_center=pad_center, placement_pad_target=place_pad,
                               carry_pad_target=carry_pad, pad_error=pad_error, cube_error=cube_error,
                               carry_distance=carry_distance, grasp_captured=new_grasp).items():
            mask = fresh[:, None] if value.ndim == 2 else fresh
            self.last_pair_rewards[key] = torch.where(mask, value, self.last_pair_rewards.get(key, value))''')
for n in ['native_reference_gate.py','full_task_contract.py','action_domain_training_bridge.py']:
    change(n,'tower_six_stage_pad_closure_v3','tower_six_stage_carry_pad_target_v4')

