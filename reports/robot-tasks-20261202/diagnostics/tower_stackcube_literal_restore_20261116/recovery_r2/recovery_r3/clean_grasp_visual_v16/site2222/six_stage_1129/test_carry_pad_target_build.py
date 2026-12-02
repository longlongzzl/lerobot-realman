from pathlib import Path
h=Path(__file__).resolve().parent;w=h/'carry_pad_target_1201'
p=w/'verify_six_stage.py';s=p.read_text('utf8')
a="""    held[id(red)][:]=True
    step()
    # Dropping beside"""
b="""    # A non-central bilateral grip must use its own pad target. Exercise the
    # effective reward including slip, lost grip, recapture and partial reset.
    tcp[:,1] += .006
    held[id(red)][:]=True
    step()
    pair=u._stack_pairs
    signals=pair.last_pair_rewards
    assert signals['grasp_captured'].all()
    original_offset=pair.grasp_offset.clone()
    actual_offset=signals['pad_center']-red.pose.p
    target=pair.ab._compute_stack_target_pos()
    assert torch.allclose(signals['placement_pad_target']-target,actual_offset,atol=1e-6)
    assert torch.allclose(actual_offset[:,1],torch.full((n,),.006),atol=1e-6)
    assert torch.allclose(signals['cube_error'],signals['pad_error'],atol=1e-5)
    # Move only the hand to its waypoint. A stranded cube cannot gain a deposit
    # or a perfect transport score, even under a stale grasp contact report.
    old_tcp=tcp.clone()
    tcp += signals['carry_pad_target']-signals['pad_center']
    step()
    signals=pair.last_pair_rewards
    assert (signals['pad_error']<1e-5).all() and (signals['cube_error']>.15).all()
    assert torch.equal(signals['carry_distance'],signals['cube_error'])
    assert not signals['valid_release'].any() and torch.equal(original_offset,pair.grasp_offset)
    tcp.copy_(old_tcp)
    held[id(red)][1]=False
    step()
    assert not pair.grasp_offset[1].any() and torch.equal(original_offset[0],pair.grasp_offset[0])
    tcp[1,1]-=.011
    held[id(red)][1]=True
    step();step()
    assert not torch.allclose(original_offset[1],pair.grasp_offset[1])
    assert abs(float((pair.last_pair_rewards['placement_pad_target']-target)[1,1])+.005)<1e-5
    # Dropping beside"""
assert a in s;s=s.replace(a,b).replace('unordered_terminal_rejected=True,','off_center_compensation=True,slip_cannot_replace_cube_progress=True,regrasp_recaptured=True,unordered_terminal_rejected=True,')
p.write_text(s,'utf8')
p=w/'check_physical_stack.py';s=p.read_text('utf8').replace('def run():','def run(offsets=(0.,0.)):')
s=s.replace('    def place(obj,half,dest,height):','    landings=[]\n    def place(obj,half,dest,pick_offset):')
s=s.replace('        move([x,y,.14],.042,20)','        y += pick_offset\n        move([x,y,.14],.042,20)')
a='''        move([dest[0],dest[1],.15],half-.001,24)
        move([dest[0],dest[1],height+.006],half-.001,18)'''
b='''        # Use the actual reward target and actual measured finger midpoint.
        # The kinematic actuator command is expressed in world coordinates.
        def pad_command(extra_height):
            s=reward.last_pair_rewards
            delta=(s['placement_pad_target']-s['pad_center'])[0].numpy().astype(float)
            delta[2]+=extra_height
            return pos+delta
        assert reward.carrying.item()
        s=reward.last_pair_rewards
        observed=(s['pad_center'][0]-obj.pose.p[0]).numpy().copy()
        delta=(s['placement_pad_target'][0].numpy()-dest.pose.p[0].numpy()).copy()
        transit=pad_command(.045)
        transit[2]=.15
        move(transit,half-.001,24)
        move(pad_command(.007),half-.001,18)
        assert reward.carrying.item()
        ideal_z=dest.pose.p[0,2].item()+half+(.025 if obj is red else .020)
        xy_error=float(np.linalg.norm(obj.pose.p[0,:2].numpy()-dest.pose.p[0,:2].numpy()))
        z_error=float(obj.pose.p[0,2])-ideal_z
        assert xy_error < (.020 if obj is red else .010) and -.004<=z_error<=.015
        assert np.linalg.norm(delta[:2]-observed[:2]) < .003
        landings.append(dict(block=obj.name,pick_offset_mm=round(1000*pick_offset,2),
            observed_pad_offset_xy_mm=(observed[:2]*1000).round(3).tolist(),
            target_pad_offset_xy_mm=(delta[:2]*1000).round(3).tolist(),
            object_xy_error_before_open_mm=round(xy_error*1000,3),object_z_error_before_open_mm=round(z_error*1000,3)))'''
assert a in s;s=s.replace(a,b).replace('move([dest[0],dest[1],.19],.042,12)','move([pos[0],pos[1],.19],.042,12)').replace('place(red,.02,blue.entity.pose.p,.095)','place(red,.02,blue,offsets[0])').replace('place(green,.015,red.entity.pose.p,.105)','place(green,.015,red,offsets[1])').replace('return dict(sequence=hist','return dict(landings=landings,sequence=hist')
p.write_text(s,'utf8')

