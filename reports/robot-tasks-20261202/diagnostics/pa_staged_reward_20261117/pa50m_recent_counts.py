from pathlib import Path
import json
a=Path('/data-training/zz/claude_robot_rl/out/pa_grasp_fresh50m_zz_20261126_r1/artifacts')
h=list(map(json.loads,(a/'health.jsonl').read_bytes().splitlines()))
print(json.dumps(dict(rounds=len(h),last_critic=max(x['iteration'] for x in h if x['critic_updates']),all={k:sum(x['training_metrics'][k] for x in h) for k in ['episodes','ever_grasp','ever_lift','stable_lift_after_retry']})))
