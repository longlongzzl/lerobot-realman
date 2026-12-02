from pathlib import Path
import json
r=Path.cwd()
for name in ['closed20_progress_grasp_zz.py','poll_pa_zz_migration.py']:
 p=r/name;s=p.read_text().replace('pa_closed20_migrated_zz_20261130_r1','pa_closed20_du_resume_20261201_r1')
 if name=='poll_pa_zz_migration.py':s=s.replace("<=848","<=944").replace(">848",">944")
 p.write_text(s)
p=r.parents[1]/'CURRENT_PA_TRAINING.json';d=json.loads(p.read_text(encoding='utf8'));d.update(id='pa_closed20_du_resume_20261201_r1',root='/data-training/zz/claude_robot_rl/out/pa_closed20_du_resume_20261201_r1',resumed_iteration=944,resumed_steps=4833280,recovery_receipt=str(r/'resume_pa_after_du_failure_zz.json'));p.write_text(json.dumps(d,indent=2),encoding='utf8')
