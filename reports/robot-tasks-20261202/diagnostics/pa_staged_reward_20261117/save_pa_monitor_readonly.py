from pathlib import Path
import json
r=Path.cwd()
m=json.loads((r/'audit_pa_monitor_readonly_zz.json').read_text(encoding='utf8'))['data']
v=json.loads((r/'audit_pa_video_evidence_readonly_22.json').read_text(encoding='utf8'))['data']
s=json.loads((r/'audit_pa_reward_sources_readonly_zz.json').read_text(encoding='utf8'))['data']
out=r/'pa_monitor_readonly_20261201';out.mkdir(exist_ok=True)
for n in ['train.py','pa_grasp_attempts.py','pa_grasp_training.py']:(out/n).write_text(m[n],encoding='utf8')
for n in ['home_task.py','staged_reward.py','grip_root_hold_credit.py','runtime/pick_anything_v11_contact_approach_20261018/grasp_logic.py','runtime/pick_anything_v11_contact_approach_20261018/pick_anything.py']:(out/Path(n).name).write_text(s[n],encoding='utf8')
(out/'eval_00977.json').write_text(json.dumps(m['latest_eval'],indent=2),encoding='utf8')
h=m['recent_health']
f=dict(read_only_remote=True,no_jobs_launched=True,health_iterations=[h[0]['iteration'],h[-1]['iteration']],actor_updates=sum(x['actor_updates'] for x in h),closed={k:sum(x['closed_start_metrics'][k] for x in h) for k in ['episodes','opened','grasp']},eval_steps=m['latest_eval']['training_completed'],eval_stats=m['latest_eval']['stats'],physical_frames_persisted=False,video_artifacts={k:d['files'] for k,d in v.items()},note='No saved physical frame sequence in the inspected current/migrated artifacts or either 4.17792M video. Counters computed in train.py are not emitted in health. Table penalty causation unproven by these records.')
(out/'audit.json').write_text(json.dumps(f,indent=2),encoding='utf8')
print(json.dumps({k:v for k,v in f.items() if k!='video_artifacts'},indent=2))
