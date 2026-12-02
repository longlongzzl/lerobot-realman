from pathlib import Path
import json
R=Path('/home/lpy/claude_exp/pa_cp3062_roi_diagnostic_22_20261126_r2')
V=Path('/home/lpy/claude_exp/pa_cp3062_policy_rgb_22_20261126_r1')
def select(p): return json.loads(p.read_text())
old=select(V/'artifacts/LIVE_GRID_LANES.json')['lanes']
now=select(R/'artifacts/ROI_PARTIAL.json')['original']['lanes']
print(json.dumps([dict(tile=y['tile'],changed=[k for k,x in a.items() if y[k]!=x],
    before_grasp_relation=y['before_attempt']) for a,y in zip(old,now)]))
