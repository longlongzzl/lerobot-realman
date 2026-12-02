from pathlib import Path
here=Path(__file__).resolve().parent
def update(name,edits):
    path=here/name
    s=path.read_text('utf8')
    for old,new in edits:
        assert s.count(old)==1,old
        s=s.replace(old,new)
    path.write_text(s,'utf8')
update('literal_two_placements.py',[
    ('        self.ab =', '        fingers = {id(link) for link in env.gripper_links}\n        self.arm_links = [link for link in env.agent.robot.links if id(link) not in fingers]\n        self.ab ='),
    ('        clean = base_ok', """        # Include the wrist and arm. The active block may only be contacted by the gripper.
        arm_hit = torch.zeros_like(upper)
        for block in (red, blue, green):
            arm_hit |= u._compute_contact_mask(self.arm_links, block)
        collision = collision | arm_hit
        clean = base_ok"""),
    ('armed & ~handoff, self.aligned','armed & ~carry & ~handoff, self.aligned'),
    ('wrong_gripper=other_gripper,','wrong_gripper=other_gripper, arm_hit=arm_hit,')])
update('verify_six_stage.py',[
    ('    table=torch.zeros','    wrist=torch.zeros_like(touches)\n    arm_link=object()\n    table=torch.zeros'),
    ('robot=NS(get_qpos=', 'robot=NS(links=[arm_link],get_qpos='),
    ('_compute_contact_mask=lambda a,b:table,', '_compute_contact_mask=lambda a,b: (wrist[:,next(i for i,v in enumerate((red,blue,green)) if v is b)] if a==[arm_link] else table),'),
    ('    expected_grip=lambda a:held[id(a)]\n',''),
    ('    touches[1,1]=True;touches[2,2]=True', '    touches[1,1]=True;touches[2,2]=True;wrist[3,1]=True'),
    ('    assert not u._stack_pairs.aligned[1]', '    assert u._stack_pairs.last_pair_rewards["arm_hit"][3] and score[3]<score[0]\n    wrist.zero_()\n    assert not u._stack_pairs.aligned[1]')])

