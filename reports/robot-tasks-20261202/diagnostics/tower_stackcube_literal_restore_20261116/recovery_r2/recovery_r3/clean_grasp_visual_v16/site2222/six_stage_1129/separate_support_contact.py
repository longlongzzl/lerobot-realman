from pathlib import Path
root=Path(__file__).parent
def edit(name,a,b):
    p=root/name;s=p.read_text('utf8');assert s.count(a)==1,a;p.write_text(s.replace(a,b),'utf8')
edit('literal_two_placements.py','fingers = {id(link) for link in env.gripper_links}','fingers = {link.name for link in env.gripper_links}')
edit('literal_two_placements.py','if id(link) not in fingers','if link.name not in fingers')
edit('verify_six_stage.py','arm_link=object()', "arm_link=NS(name='wrist')")
edit('literal_two_placements.py','legal_seat_contact = self.over_goal & upright_pose & release_window','legal_seat_contact = upright_pose & release_window')
edit('verify_six_stage.py','    # Lift first',"""    # A centred stationary load is neutral even if no legal drop took place.
    assert not u._stack_pairs.last_pair_rewards['wrong_block'][4]
    assert not u._stack_pairs.last_pair_rewards['valid_release'][4]
    # Lift first""")
for f in ('build_stage.py','build_smoke.py'):
    edit(f,'six_stage_contact_s1_2222_20261129_r2','six_stage_contact_s1_2222_20261129_r3')
for f in ('build_smoke.py','check_smoke.py','smoke_progress.py'):
    edit(f,'eval_tower_sixstage_reward_readback_2222_20261129_r2','eval_tower_sixstage_reward_readback_2222_20261129_r3')
edit('build_smoke.py','counts=torch.zeros(12','counts=torch.zeros(15')
edit('build_smoke.py',"active & rg['valid_release']]", """active & rg['valid_release'],
                      active & rg['arm_hit'],active & rg['wrong_block'],active & rg['wrong_block'] & ~rg['arm_hit'] & ~wrong_touch]""")
edit('check_smoke.py',"'legal_release_controls']","'legal_release_controls','arm_hit','wrong_block','wrong_block_only']")

