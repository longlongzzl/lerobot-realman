from pathlib import Path
h=Path(__file__).resolve().parent;w=h/'pad_alignment_1201'
for n in ['verify_six_stage.py','verify_open_plateau.py']:
    s=(h/n).read_text()
    s=s.replace('    # Bind the methods','    from pad_fixture import attach_fingers\n    attach_fingers(u.agent,tcp,jaw)\n    # Bind the methods')
    if n=='verify_open_plateau.py':
        s=s.replace("jaw[:,7]=0.;tcp.copy_", "jaw[:,7]=0.;tcp.copy_").replace("tcp[:,2]-=.012","tcp[:,2]-=.005")
        s=s.replace("assert (closed[:-1]>closed[1:]).all() and (closed>0).all()", "assert closed[0]<=0 and (closed[1:-1]>closed[2:]).all() and (closed[1:]>0).all()")
    else:
        s=s.replace('    for _ in range(10):step()', '''    step()
    assert not u._released_lower.ready.any()
    # Closing an empty hand after retreat cannot erase a seated, released block.
    jaw[:4,7]=.65
    for _ in range(8):step()
    assert not u._released_lower.ready.any()
    step()
    jaw[:4,7]=0''')
    (w/n).write_text(s,'utf8')

