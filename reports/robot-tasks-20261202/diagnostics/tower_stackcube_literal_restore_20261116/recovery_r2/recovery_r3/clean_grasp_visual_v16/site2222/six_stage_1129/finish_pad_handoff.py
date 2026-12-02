from pathlib import Path
h=Path(__file__).resolve().parent
p=h/'pad_alignment_1201/literal_two_placements.py'
s=p.read_text('utf8').replace('from grasp_alignment import closing_geometry\n','from grasp_alignment import closing_geometry, rotation\n')
old='        lifted = clean & carry & (self.lifted_approach | (z >= .008))'
new='''        support = torch.where(upper[:, None], red.pose.raw_pose, blue.pose.raw_pose)
        support_half = torch.where(upper, .020, .025)
        cube_z_radius = half * rotation(cube[:, 3:])[:, 2, :].abs().sum(-1)
        support_z_radius = support_half * rotation(support[:, 3:])[:, 2, :].abs().sum(-1)
        air_gap = source[:, 2] - cube_z_radius - support[:, 2] - support_z_radius
        # A clean bilateral regrasp in free air is a valid approach even if it
        # occurs less than one 20 Hz sample above the final support surface.
        airborne = carry & (air_gap > .001) & (target_force < .01)
        lifted = clean & carry & (self.lifted_approach | airborne)'''
assert old in s
s=s.replace(old,new).replace('arrived = clean & self.lifted_approach & release_window','arrived = clean & (self.lifted_approach | airborne) & release_window')
p.write_text(s,'utf8')
for previous, final, substitutions in [
    ('make_pad_stage','make_final_pad_stage',[('tower_pad_closure_s1_2222_20261201_r1','tower_pad_closure_s1_2222_20261201_r2'),("h/'stage_pad_closure.py'","h/'stage_pad_closure_final.py'")]),
    ('build_pad_native_check','build_final_pad_native',[('tower_pad_closure_physics_2222_20261201_r1','tower_pad_closure_physics_2222_20261201_r2'),('tower_pad_closure_s1_2222_20261201_r1','tower_pad_closure_s1_2222_20261201_r2'),("h/'queue_pad_native.py'","h/'queue_pad_native_final.py'")]),
    ('read_pad_native','read_pad_native_final',[('_20261201_r1','_20261201_r2')]),
    ('watch_pad_native','watch_pad_native_final',[('read_pad_native','read_pad_native_final'),("d['tail'][-240:]","d.get('tail','')[-240:]")]),
    ('save_pad_review','save_final_pad_review',[('stage_pad_closure.result','stage_pad_closure_final.result'),('read_pad_native.result','read_pad_native_final.result'),('_2222_20261201_r1','_2222_20261201_r2')])]:
    t=(h/(previous+'.py')).read_text('utf8')
    for was,into in substitutions:
        assert was in t,(previous,was)
        t=t.replace(was,into)
    (h/(final+'.py')).write_text(t,'utf8')

