import base64
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

BASE = Path('/home/lpy/claude_exp')
V = BASE / 'pa_cp3062_policy_rgb_22_20261126_r1'
W = BASE / 'pa_cp3062_roi_diagnostic_22_20261126_r2'
Q = Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
CP = BASE / 'pa_simple_grasp_102k_22_20261125_r1/artifacts/resume.pt'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_text())
def save(p, x):
    p.write_text(json.dumps(x, indent=2))
pins = read(V / 'INPUT_PINS.json')
rows = [json.loads(x) for x in (Q/'queue.jsonl').read_bytes().splitlines() if x.strip()]
job = next(x for x in rows if x['id'] == V.name)
assert job['status'] == 'completed' and job['exit_code'] == 0 and read(job['lease'])['status'] == 'idle'
assert not W.exists() and all(x['id'] != W.name for x in rows)
assert shutil.disk_usage(BASE).free > 3*1024**3 and all(sha(p) == h for p,h in pins.items())
assert pins[str(CP)] == '2c93461dea626a2ed83ffbbce57f962e520f5d1a52b2c41fb9cad8839cdd2ca0'
video = read(V/'artifacts/VIDEO_RESULT.json')
assert video['stats']['ever_lift'] == 8 and video['video_source'] == 'actor observation rgb_0'
assert video['model_digest'] == '70c2e5c5bfd0f47f37af0a6d3d01e1aefe64024c0a883aee770feedf0a4bf768'
W.mkdir()
(W/'artifacts').mkdir()
(W/'tmp').mkdir()
for p in map(Path, pins):
    if p.parent == V and p.name not in ('replay_worker.py','record_cp3062_policy_rgb_video.py','VIDEO_PREFLIGHT.json'):
        shutil.copyfile(p, W/p.name)
module = base64.b64decode('__PAYLOAD__').decode('ascii')
compile(module, str(W/'cp3062_roi_diagnostic.py'), 'exec')
(W/'cp3062_roi_diagnostic.py').write_text(module)
worker = (V/'replay_worker.py').read_text()
assert 'ROOT=Path(__file__).resolve().parent' in worker and 'torch.optim.Adam.step=deny_optimizer_updates' in worker
old = " from record_cp3062_policy_rgb_video import record\n record(ROOT,u,agent,sample,reset,step,budget,save,parent['model_digest'],attempt_observation_frames)"
new = """ from cp3062_roi_diagnostic import run
 run(ROOT,u,agent,sample,reset,step,budget,save,parent['model_digest'],attempt_observation_frames,
     lambda: capture_rng(torch,np,random),lambda r: restore_rng(r,torch,np,random))"""
assert worker.count(old) == 1
worker = worker.replace(old, new)
# Paired variants intentionally replay identical material draws.
reset_audit = "   else:runtime_audit.capture(env)"
matched_reset = """   elif tag in ('eval_roi_diagnostic_fixed_center','eval_roi_diagnostic_true_box'):
    save('MATCHED_RESET_MATERIALS_'+tag+'.json',dict(materials=runtime_audit.readback(u),intentional_same_seed=True))
   else:runtime_audit.capture(env)"""
assert worker.count(reset_audit) == 1
worker = worker.replace(reset_audit, matched_reset)
compile(worker, str(W/'replay_worker.py'), 'exec')
(W/'replay_worker.py').write_text(worker)
budget = read(V/'BUDGET.json')
budget = {k:(0 if not k.endswith('_cap') else 15360 if k in ('evaluation_cap','physical_cap') else v) for k,v in budget.items()}
save(W/'BUDGET.json', budget)
s = Path('/home/lpy/claude_exp/pa_home_splitclip_20261101/pick_anything_v11_contact_approach_20261018')
env_source = s/'parent_v52.py'
roi_source = s/'ppo_rgb_pick_anything_v1.py'
assert 'def _append_visual_info(' in env_source.read_text() and 'actor_seg = cam_data["segmentation"][..., 0]' in env_source.read_text()
assert 'bbox = bbox * vis.unsqueeze(-1)' in roi_source.read_text()
save(W/'ROI_PREFLIGHT.json', dict(passed=True, same_scene_seed=300104, modes=['original','fixed_center','true_box'],
    checkpoint_sha256=pins[str(CP)], evaluation_cap=15360, training_cap=0, optimizer_cap=0))
new_pins = {str(p):sha(p) for p in W.iterdir() if p.is_file() and p.name!='BUDGET.json'}
for p in (CP, env_source, roi_source, V/'artifacts/VIDEO_RESULT.json', V/'artifacts/LIVE_GRID_LANES.json'):
    new_pins[str(p)] = sha(p)
save(W/'INPUT_PINS.json', new_pins)
print(json.dumps(dict(staged=True, directory=str(W), pinned=len(new_pins), budget=budget)))

