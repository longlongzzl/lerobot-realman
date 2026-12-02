from pathlib import Path
import json
d=Path('/data4/py/codex_tower_current').resolve()
out={}
for file,terms in [('literal_two_placements.py',['self.ca=','upper=self.upper_carry','self.ca,obs']),('reference/task_source.py',['def _compute_stack_target_pos','target_pos = self.cube_b.pose.p.clone()', 'self.target_cuboid_half_height','+ self.cube_half_sizes']),('full_task_contract.py',['ca = ']),('green_carry_reward.py',['use_transport =','difference =','far =','difference[:, 2]','place_reward =','carry_score ='])]:
    lines=(d/file).read_text(encoding='utf-8-sig').splitlines()
    out[file]=[(i+1,l.strip()) for i,l in enumerate(lines) if any(s in l for s in terms) and (file!='reference/task_source.py' or 1046<=i<=1058)]
print(json.dumps(out))

