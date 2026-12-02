"""Prepare the 4-by-4 frozen evaluation replay on the checkpoint's host."""
import base64
from pathlib import Path

local=Path(__file__).resolve().parent
stage=r'''
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

BASE=Path('/home/lpy/claude_exp')
P=BASE/'pa_simple_grasp_102k_22_20261125_r1'
R=BASE/'pa_cp3062_grasp_grid_22_20261126_r2'
CP=P/'artifacts/resume.pt'
Q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
SHA='2c93461dea626a2ed83ffbbce57f962e520f5d1a52b2c41fb9cad8839cdd2ca0'
SEED=300104
def read(p):return json.loads(Path(p).read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

assert sha(CP)==SHA and not (R/'INPUT_PINS.json').exists() and not (R/'artifacts/ONCE.json').exists()
q=[json.loads(l) for l in (Q/'queue.jsonl').read_text().splitlines() if l.strip()]
source=next(x for x in q if x['id']==P.name)
assert source['status']=='completed' and source['exit_code']==0 and read(source['lease'])['status']=='idle'
assert all(x['id']!=R.name for x in q)
retired=BASE/'pa_cp3062_grasp_grid_22_20261126_r1'
prev=next(x for x in q if x['id']==retired.name)
assert prev['status']=='failed' and prev['exit_code']==1 and read(prev['lease'])['status']=='idle'
cost=read(retired/'BUDGET.json')
assert cost['evaluation_completed']==816 and cost['training_completed']==cost['optimizer_attempted']==0
pinned=read(P/'INPUT_PINS.json')
assert all(sha(path)==digest for path,digest in pinned.items())
assert read(P/'artifacts/RESULT.json')['final']['label']=='grasp_retry_dev64'
assert shutil.disk_usage(BASE).free>3*1024**3
archive=P/'artifacts'/('trace_eval_grasp_retry_dev64_%d.json'%SEED)
trace=read(archive)['trace']
assert len(trace)==320
reset=next(row for row in map(json.loads,(P/'artifacts/resets.jsonl').read_text().splitlines())
           if (row['tag'],row['seed'])==('eval_grasp_retry_dev64',SEED))
lanes=[x for x in read(P/'artifacts/GRASP_RETRY_EVAL_grasp_retry_dev64.json')['lanes'] if x['seed']==SEED]
assert len(lanes)==16 and sum(x['ever_lift'] for x in lanes)==6
assert [x['lane'] for x in lanes if x['stable_lift_after_retry']]==[13]
R.mkdir(exist_ok=True);(R/'artifacts').mkdir(exist_ok=True);(R/'tmp').mkdir(exist_ok=True)
for path in pinned:
    f=Path(path)
    if f.parent==P and (f.suffix=='.py' or f.name.startswith(('NATIVE_','REUSED_')) or f.name=='CPU_PREFLIGHT.json'):
        shutil.copyfile(f,R/f.name)
save(R/'ARCHIVED_SEED.json',dict(seed=SEED,trace=trace,lanes=lanes,reset=reset,trace_sha=sha(archive)))
save(R/'PRIOR_RECORDING_COST.json',dict(earlier_replay=retired.name,eval_controls=816,optimizer_updates=0,
    reason='The original recorder required bitwise agreement with old frame events; the video now reports this real rollout.'))
(R/'record_cp3062_grasp_grid_video.py').write_bytes(base64.b64decode(__RECORDER__))

c=read(P/'CONTRACT.json')
c.update(parent_iteration=3062,resume_checkpoint_sha256=SHA,checkpoint=str(CP),
         wall_seconds=1200,output_cap_bytes=536870912,critic_stage_warmup_reset=False)
save(R/'CONTRACT.json',c)
w=(P/'continuation_worker.py').read_text().split(' def save_checkpoint(iteration):')[0]
def patch(old,new):
    global w
    assert w.count(old)==1,old
    w=w.replace(old,new)
patch(' import gymnasium as gym',' import gymnasium as gym\n from mani_skill.utils import sapien_utils')
patch(' **std_patch.config_from_v22()),rgb=True,depth=False,state=True)',
      ' human_render_camera_configs=dict(pose=sapien_utils.look_at([1.0,-.9,.67],[.18,.0,.14]),width=448,height=336,fov=1.12),\n  render_mode="rgb_array",**std_patch.config_from_v22()),rgb=True,depth=False,state=True)')
assert w.count("ROOT/'resume_parent.pt'")==4
w=w.replace("ROOT/'resume_parent.pt'",'Path('+repr(str(CP))+')')
patch(" bank=OwnGraspBank(ROOT,real_torch_load,np,torch)\n","")
a=w.index(' clear_critic_first_moment(critic_optimizer)')
b=w.index(' assert budget.read()',a)
w=w[:a]+w[b:]
w=''.join(line for line in w.splitlines(keepends=True) if not line.startswith(' assert budget.read()'))
patch(" torch.load=forbid_load",""" torch.load=forbid_load
 def deny_optimizer_updates(*args,**kwargs):
  raise RuntimeError('Frozen evaluation forbids optimizer updates')
 torch.optim.Adam.step=deny_optimizer_updates""")
w+="""
 from record_cp3062_grasp_grid_video import record
 record(ROOT,u,agent,sample,reset,step,budget,save,parent['model_digest'],attempt_observation_frames)
 assert model_digest(agent.state_dict())==parent['model_digest']
 assert all(sha(p)==h for p,h in pins.items())
 env.close();torch.cuda.synchronize()

if __name__=='__main__':
 try:main();sys.stdout.flush();sys.stderr.flush();os._exit(0)
 except BaseException:
  save('FAILURE.json',dict(traceback=traceback.format_exc()))
  traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
"""
compile(w,str(R/'replay_worker.py'),'exec')
(R/'replay_worker.py').write_text(w)
save(R/'BUDGET.json',dict(physical_attempted=0,physical_completed=0,evaluation_attempted=0,evaluation_completed=0,
    training_attempted=0,training_completed=0,optimizer_attempted=0,optimizer_completed=0,
    physical_cap=5120,evaluation_cap=5120,training_cap=0,optimizer_cap=0))
check=r"""
import json,sys
from pathlib import Path
import imageio_ffmpeg
import torch
from PIL import Image,ImageDraw,ImageFont
cp=torch.load(sys.argv[1],map_location='cpu',weights_only=False)
assert cp['iteration']==3062 and cp['reward_version']=='v12_simple_physical_grasp'
assert cp['model_digest']=='70c2e5c5bfd0f47f37af0a6d3d01e1aefe64024c0a883aee770feedf0a4bf768'
assert all(bool(v.isfinite().all()) for v in cp['model'].values())
canvas=Image.new('RGB',(1848,1568))
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
assert ImageDraw.Draw(canvas).textlength('Regrasp',font=font)>0
assert Path(imageio_ffmpeg.get_ffmpeg_exe()).is_file() and not torch.cuda.is_initialized()
print(json.dumps(dict(model_digest=cp['model_digest'],checkpoint_iteration=cp['iteration'])))
"""
p=subprocess.run(['/home/lpy/anaconda3/envs/maniskill3/bin/python','-B','-c',check,str(CP)],
    stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True,timeout=90,
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',PYTHONNOUSERSITE='1',TMPDIR=str(R/'tmp')))
assert p.returncode==0,p.stderr[-4500:]
cpu=json.loads(p.stdout.splitlines()[-1])
save(R/'VIDEO_PREFLIGHT.json',dict(passed=True,seed=SEED,checkpoint_sha256=SHA,lanes=16,**cpu))
pins={str(p):sha(p) for p in R.iterdir() if p.is_file() and p.name not in {'INPUT_PINS.json','BUDGET.json'}}
pins[str(CP)]=SHA
for path in (archive,P/'artifacts/GRASP_RETRY_EVAL_grasp_retry_dev64.json'):
    pins[str(path)]=sha(path)
save(R/'INPUT_PINS.json',pins)
print(json.dumps(dict(staged=True,root=str(R),pins=len(pins),checkpoint=cpu,evaluation_only=True)))
'''
stage=stage.replace('__RECORDER__',repr(base64.b64encode((local/'record_cp3062_grasp_grid_video.py').read_bytes()).decode()))
register=(local/'register_cp3042_video_remote.py').read_text(encoding='utf-8')
changes={
    '/myhome/lpy/pa_relocated_acquire_first_20261117_r1/mirror/pa_cp3042_home_video_7009_20261124_r1':'/home/lpy/claude_exp/pa_cp3062_grasp_grid_22_20261126_r2',
    '/myhome/lpy/claude_exp_queue_20261027/claude_queue':'/home/lpy/claude_exp_queue_20261027/claude_queue',
    '34c58e4d1451c2330af9aa60f31877785d8365d07174b07af4f7eefefdd010ea':'9fee1d0c4c6389915b819e4c48d8b342bfe8288e64beaab575c307bc2df836f3',
    "host='7009'":"host='22'",
    'max_runtime_seconds=900':'max_runtime_seconds=1200',
    "'wall_seconds':900":"'wall_seconds':1200",
    '我看看视频，继续':'给我搞一个4×4的评估视频看看',
    'CP3042 frozen normal-start replay of seed 300101, 5120 evaluation controls, zero training and zero optimization':'CP3062 frozen ordinary evaluation, seed 300104, 16 native lanes, render-only camera, 5120 evaluation controls and zero learning',
}
for old,new in changes.items():
    assert register.count(old)==1,old
    register=register.replace(old,new)
for name,code in [('stage_pa_cp3062_grasp_grid_22_remote.py',stage),('register_pa_cp3062_grasp_grid_22_remote.py',register)]:
    compile(code,name,'exec')
    (local/name).write_text(code,encoding='utf-8')

