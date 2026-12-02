from pathlib import Path
h=Path(__file__).resolve().parent
dir=h/'pad_alignment_1201'
def edit(name,before,after):
    f=dir/name
    t=f.read_text('utf8')
    assert t.count(before)==1,(name,before)
    f.write_text(t.replace(before,after),'utf8')
edit('full_task_factory.py','def install(asset_dir):','''def record_ordered_outcome(env, info, physical_success):
    """Report both the geometric benchmark and completion of the two legal releases."""
    info['physical_success'] = physical_success
    env.compute_dense_reward(None, None, info)
    info['success'] = env._stack_pairs.last_pair_rewards['full_ordered']


def install(asset_dir):''')
edit('full_task_factory.py',"""            info.update(g);info['success']=success
            info['gripper_cube_contacts']=touch""","""            info.update(g)
            info['gripper_cube_contacts'] = touch
            record_ordered_outcome(self, info, success)""")
edit('literal_two_placements.py',"""        complete = upper & clear & info['success']""","""        physically_stable = info['physical_success'] if 'physical_success' in info else info['success']
        complete = upper & clear & physically_stable""")
edit('verify_six_stage.py',"""        value=u.compute_normalized_dense_reward(None,None,info).clone()""","""        full_task_factory.record_ordered_outcome(u,info,info['success'])
        if info['physical_success'][4]:
            assert not info['success'][4]
        value=u.compute_normalized_dense_reward(None,None,info).clone()""")
edit('verify_six_stage.py','    ids=torch.tensor([0,2])','''    # The fifth lane has never handed off. Quietly seating both boxes by
    # external placement satisfies the geometric benchmark but cannot terminate.
    green.pose.p[4]=red.pose.p[4];green.pose.p[4,2]+=.035
    for _ in range(21):step()
    assert not u._stack_pairs.last_pair_rewards['full_ordered'][4]
    assert u._stack_pairs.last_pair_rewards['full_ordered'][0]
    ids=torch.tensor([0,2])''')
edit('verify_six_stage.py','natural_contact_exempt=True,','unordered_terminal_rejected=True,natural_contact_exempt=True,')
edit('check_physical_stack.py','from full_task_contract import current_geometry, advance','from full_task_contract import current_geometry, advance\nfrom full_task_factory import record_ordered_outcome')
edit('check_physical_stack.py','    reward=StackCubeTwoPlacements(u)','    reward=StackCubeTwoPlacements(u)\n    u._stack_pairs=reward\n    u.compute_dense_reward=reward.reward')
edit('check_physical_stack.py','            reward.reward(None,None,info)','            record_ordered_outcome(u,info,success)\n            assert not info[\'success\'] or info[\'physical_success\']')
edit('check_physical_stack.py',"full_stable20=bool(reward.finished)","full_stable20=bool(reward.last_pair_rewards['full_ordered'])")
for prev,into in [('make_final_pad_stage','make_ordered_pad_stage'),('build_final_pad_native','build_ordered_pad_native'),('read_pad_native_final','read_pad_native_ordered'),('watch_pad_native_final','watch_pad_native_ordered'),('save_final_pad_review','save_ordered_pad_review')]:
    t=(h/(prev+'.py')).read_text('utf8').replace('_2222_20261201_r2','_2222_20261201_r3').replace('stage_pad_closure_final','stage_pad_closure_ordered').replace('queue_pad_native_final','queue_pad_native_ordered').replace('read_pad_native_final','read_pad_native_ordered')
    if prev=='make_final_pad_stage':
        t=t.replace("in ['literal_two_placements.py'","in ['full_task_factory.py','literal_two_placements.py'")
    (h/(into+'.py')).write_text(t,'utf8')

