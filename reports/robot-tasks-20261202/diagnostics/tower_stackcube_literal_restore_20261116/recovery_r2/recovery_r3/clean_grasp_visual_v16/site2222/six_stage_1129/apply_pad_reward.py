from pathlib import Path
h=Path(__file__).resolve().parent
w=h/'pad_alignment_1201'
s=(h/'open_plateau_reward.py').read_text()
s=s.replace('from release_history import ReleaseHistory','from release_history import ReleaseHistory\nfrom grasp_alignment import closing_geometry')
s=s.replace('self.centered_path = torch.zeros_like(self.aligned)','self.centered_path = torch.zeros_like(self.aligned)\n        self.seated_release = torch.zeros_like(self.aligned)')
s=s.replace('self.centered_path, self.finished','self.centered_path, self.seated_release, self.finished')
s=s[:s.index('        tcp_delta =')]+'''        cube = torch.where(upper[:, None], green.pose.raw_pose, red.pose.raw_pose)
        half = torch.where(upper, .015, .020)
        pick_distance, can_close, centered = closing_geometry(
            u.agent.finger1_link.pose.raw_pose, u.agent.finger2_link.pose.raw_pose, cube, half)
'''+s[s.index('        goal_delta ='):]
s=s.replace('armed = near_pick & clean & ((openness >= .70) | self.aligned)','''# The physical gap already tests whether this cube fits. A measured
        # bilateral grasp is also direct evidence when contact deforms the gap.
        armed = clean & (can_close | (self.aligned & centered) | held)''')
s=s.replace('carry = held & (self.carrying | (self.aligned & near_pick & clean))','carry = held & (self.carrying | (self.aligned & clean))')
s=s.replace('over = (self.over_goal & (carry | self.releasing | release_window)) | (carry & clean & above)','over = clean & ((self.over_goal & (xy <= tolerance) & (carry | self.releasing)) | (carry & above))')
s=s.replace('clear = release & (openness >= .65) & ~held & ~touching_source & seated','''clear = (self.seated_release | (release & (openness >= .65))) & clean & ~held & ~touching_source & seated
        release = release | clear''')
s=s.replace('self.finished = self.finished | (fresh & complete)','self.finished = self.finished | (fresh & complete)\n        self.seated_release = torch.where(fresh, clear & ~handoff, self.seated_release)')
s=s.replace('The same measured aperture arms the close phase. Once open enough,','The approach opening term saturates. Once open enough,')
s=s.replace('dict(stage=phase, wrong_gripper','dict(stage=phase, can_close=can_close, closing_distance=pick_distance, wrong_gripper')
(w/'literal_two_placements.py').write_text(s,'utf8')
for name in ['action_domain_training_bridge.py','full_task_contract.py','native_reference_gate.py']:
    p=w/name;t=p.read_bytes().replace(b'tower_six_stage_open_plateau_v2',b'tower_six_stage_pad_closure_v3');p.write_bytes(t)

