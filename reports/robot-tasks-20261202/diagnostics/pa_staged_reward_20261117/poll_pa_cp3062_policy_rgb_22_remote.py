"""Poll the video replay and independently verify its finished file metadata."""
import hashlib,json
from pathlib import Path

Q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
R=Path('/home/lpy/claude_exp/pa_cp3062_policy_rgb_22_20261126_r1')
A=R/'artifacts'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

job=next(x for x in (json.loads(l) for l in (Q/'queue.jsonl').read_text().splitlines() if l.strip()) if x['id']==R.name)
lease=read(job['lease']) if job.get('lease') else {}
out={k:job.get(k) for k in ('id','status','exit_code','gpu','reason')}
out['lease_status']=lease.get('status')
out['budget']=read(R/'BUDGET.json')
for n in ['VIDEO_PROGRESS.json','VIDEO_RESULT.json','FAILURE.json']:
    if (A/n).exists():out[n]=read(A/n)
if job['status']=='completed':
    assert job['exit_code']==0 and lease['status']=='idle'
    info=out['VIDEO_RESULT.json']
    assert info['stats']['episodes']==16 and info['labels_from_video_trajectory']
    assert info['video_source']=='actor observation rgb_0' and info['added_observer_cameras']==0
    assert info['capture_tensor_shape']==[16,128,128,3] and info['recorded_observation_images']==5136
    assert info['model_ids_and_scale_match'] and info['deterministic_actor'] and info['interventions']==0
    assert info['budget']==out['budget'] and out['budget']['evaluation_completed']==5120
    assert out['budget']['training_completed']==out['budget']['optimizer_attempted']==0
    assert all(sha(p)==h for p,h in read(R/'INPUT_PINS.json').items())
    assert info['filename']=='CP3062_training_view_4x4_seed300104.mp4'
    video=A/info['filename']
    assert video.stat().st_size==info['bytes']
    out['sha256']=sha(video)
if (R/'run.log').exists():
    out['log_tail']=(R/'run.log').read_bytes()[-2200:].decode(errors='replace')
print(json.dumps(out))

