from pathlib import Path
import json
w=Path('/data-training/zz/claude_robot_rl/out/pa_closed20_du_resume_20261201_r1')
names=['home_task.py','staged_reward.py','grip_root_hold_credit.py','runtime/pick_anything_v11_contact_approach_20261018/grasp_logic.py','runtime/pick_anything_v11_contact_approach_20261018/pick_anything.py']
d={n:(w/n).read_text() for n in names}
old=w.parent/'pa_closed20_migrated_zz_20261130_r1'
d['older_artifacts']=[p.name for p in (old/'artifacts').iterdir()]
print(json.dumps(d))
