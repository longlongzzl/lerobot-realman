"""Export one verified observation and measured support coordinates for a diagnostic figure."""
import ast
from pathlib import Path
here=Path(__file__).resolve().parent
s=(here/'score_held_visual_2050.py').read_text('utf8')
inner=next(n.value.value for n in ast.parse(s).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='code')
needle="                rows.append(dict(seed=b['seed'],lane=int(lane),t=int(tick),"
assert inner.count(needle)==1
inner=inner.replace(needle,"""                if (b['seed'],lane,tick)==(30005,22,200):
                    from base64 import b64encode
                    sample=dict(seed=b['seed'],lane=int(lane),tick=int(tick),model=rep['model'],
                        raw=b64encode(h['rgb'][j+k].tobytes()).decode(),role=b64encode(role_image[k].numpy().tobytes()).decode(),
                        red_box=redbox.tolist(),red_center=red.tolist(),raw_red=raw_red.tolist(),
                        support=support.tolist(),goal=project(goal_xyz).tolist(),green=green.tolist(),
                        native_action_error=float(delta[k]),support_error=error(support,red))
"""+needle)
start=inner.index('print(json.dumps(dict(model=rep')
inner=inner[:start]+"assert sample['native_action_error']<2e-4 and worst_trajectory_error<2e-5\nprint(json.dumps(sample))\n"
outer=s[:s.index('code=')]+'code='+repr(inner)+'\n'+s[s.index("p=subprocess.run"):]
compile(outer,'export_visual_frame','exec')
(here/'export_visual_frame_2050.py').write_text(outer,'utf8')
