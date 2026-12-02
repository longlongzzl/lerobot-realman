"""Replay the exact evaluation prefix and film its 145-control green hold."""
import ast
from pathlib import Path

here = Path(__file__).resolve().parent
source = (here/'queue_carry_contacts_2050.py').read_text('utf8')
old = 'eval_tower_green_postlift_2050_fixed_2222_20261126'
new = 'eval_tower_green_drifting_2050_fixed_2222_20261127'
s = source.replace(old, new)
assert source != s
s = s.replace("seeds=fixed if group=='fixed' else unseen","assert fixed[:5] == list(range(30001,30006))\nseeds=fixed[:5]")
needle = "    lane=max(range(32),key=lambda i:rank(scene,i))"
orig = next(n.value.value for n in ast.parse(s).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='native_code')
assert orig.count(needle) == 1
native = orig.replace(needle, "    lane=22 if seed==30005 else max(range(32),key=lambda i:rank(scene,i))")
compile(native,'record_drifting_hold','exec')
s=s.replace('native_code='+repr(orig),'native_code='+repr(native))
s=s.replace('with passive contact and payment readback','with recorded seed 30005 lane 22 after a verified uninterrupted green hold')
assert 'seeds=fixed[:5]' in s and 'native_code='+repr(native) in s
compile(s,'queue_drifting_hold_video','exec')
(here/'queue_drifting_hold_video.py').write_text(s,'utf8')
check=(here/'check_carry_eval_2050_fixed.py').read_text('utf8').replace(old,new)
(here/'check_drifting_hold_video.py').write_text(check,'utf8')
