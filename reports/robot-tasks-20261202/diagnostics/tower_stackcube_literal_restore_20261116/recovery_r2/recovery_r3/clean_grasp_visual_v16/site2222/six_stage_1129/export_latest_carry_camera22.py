from pathlib import Path
import json, os, subprocess
code = """
import base64, hashlib, io, json
from pathlib import Path
import numpy as np
root = Path('/home/lpy/claude_exp/ours_tower_carry_pad_target_s1_22_20261201_r1/artifacts/native')
evaluations = sorted(root.glob('evaluation_*.json'), reverse=True)
for f in evaluations:
    ev=json.loads(f.read_bytes())
    if ev.get('reward_version') != 'tower_six_stage_carry_pad_target_v4':
        continue
    it=ev['iteration']; seed=30002
    camera=root/'camera'/('inputs_%04d_%d.npz'%(it,seed))
    if camera.is_file():
        break
else:
    raise RuntimeError('No completed evaluation with camera input on this run')
scene=next(s for s in ev['scenes'] if s['seed']==seed)
assert ev['episodes']==256 and scene['no_auto_reset'] and it*12288==ev['training_model_step']
with np.load(camera,allow_pickle=False) as v:
    lane=0
    i=int(np.where(v['lanes']==lane)[0].item())
    end=scene['original_episode_end_steps'][lane]
    active=v['active'][:,i].astype(bool)
    assert np.array_equal(v['tick'][active],np.arange(0,end,4))
    frames=v['rgb'][active,i]
    assert frames.shape==(len(range(0,end,4)),128,128,3) and frames.dtype==np.uint8
    assert bool(v['full'][i])==bool(scene['success_flags'][lane])
payload=io.BytesIO()
np.savez_compressed(payload,rgb=frames)
raw=payload.getvalue()
q=scene['physical_quality']
print(json.dumps(dict(iteration=it,steps=ev['training_model_step'],newest_eval=evaluations[0].stem,seed=seed,lane=lane,
    controls=end,frame_count=len(frames),source=str(camera),full=bool(scene['success_flags'][lane]),grasp=bool(q['grasp3_flags'][lane][0]),lift=bool(q['stable_lift4cm10_flags'][lane][0]),lower=bool(q['placement10_flags'][lane][0]),hw=[128,128],digest=hashlib.sha256(raw).hexdigest(),payload=base64.b64encode(raw).decode())))
"""
p=subprocess.run(['/home/lpy/anaconda3/envs/maniskill3/bin/python','-B','-c',code],stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1'))
if p.returncode:raise RuntimeError(p.stderr.decode()[-700:])
print(p.stdout.decode().strip())
