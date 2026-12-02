from pathlib import Path
d=Path(__file__).resolve().parent
f=d/'build_contact_replay22.py'
s=f.read_text('utf8')
anchor="compile(n,'native_replay.py','exec')"
assert s.count(anchor)==1
s=s.replace(anchor,"if not group.startswith('baseline_'):\n    from instrument_current_policy import instrument\n    n=instrument(n)\n"+anchor)
f.write_text(s,'utf8')
f=d/'collect_replay22.txt'
s=f.read_text('utf8')
anchor="    scene=max(scenes"
i=s.index(anchor)
s=s[:i]+"""    if 'paired_release_flags' in scenes[0]:
        flags=scenes[0]['paired_release_flags'].keys()
        out['same_steps_release']={k:sum(sum(s['paired_release_flags'][k]) for s in scenes) for k in flags}
"""+s[i:]
f.write_text(s,'utf8')
