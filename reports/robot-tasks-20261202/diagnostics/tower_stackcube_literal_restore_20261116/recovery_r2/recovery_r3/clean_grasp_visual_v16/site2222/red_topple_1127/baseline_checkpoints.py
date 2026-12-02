from pathlib import Path
import json
here=Path(__file__).resolve().parent
src=(here/'audit_baseline.py').read_text('utf8')
old="assert total['episodes']==256 and total['ordered_lowers']==181 and total['toppled_ordered']==19"
assert src.count(old)==1
src=src.replace(old,"assert total['episodes']==256")
a="folder = Path('/data4/py/eval_tower_green_postlift_2441_fixed_2222_20261126/artifacts')"
b="folder = Path('/data4/py/eval_tower_green_postlift_%04d_fixed_2222_20261126/artifacts' % int(__import__('sys').argv[1]))"
assert src.count(a)==1
src=src.replace(a,b)
i=src.index("p=subprocess.run(")
body=src[i:].replace("'-c',worker]","'-c',worker,str(checkpoint)]").replace("print(p.stdout.strip())","scores[checkpoint]=json.loads(p.stdout)")
src=src[:i]+"scores={}\nfor checkpoint in (1230,1394,1640,2050,2441):\n"+'\n'.join('    '+l for l in body.splitlines())+"\nprint(json.dumps(scores))\n"
compile(src,'audit_previous_checkpoint_series','exec')
(here/'audit_previous_checkpoint_series.py').write_text(src,'utf8')

