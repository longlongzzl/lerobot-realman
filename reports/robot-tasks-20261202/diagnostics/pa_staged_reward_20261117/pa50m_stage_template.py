import base64,io,zipfile,json,os,hashlib,subprocess
from pathlib import Path
B=Path('/data-training/zz/claude_robot_rl')
W=B/'out/pa_grasp_fresh50m_zz_20261126_r1'
W.mkdir(exist_ok=True)
assert not (W/'artifacts/ONCE.json').exists()
(W/'artifacts').mkdir(exist_ok=True)
(W/'tmp').mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode('PAYLOAD64'))) as z:
 z.extractall(str(W))
R=W/'runtime'
S=R/'pick_anything_v11_contact_approach_20261018'
p=B/'out/pa_v9r_s3_telemetry640_20261109/RUNTIME_SPEC.json'
spec=json.loads(p.read_text())
for name in ['urdf','texture','move.glb']:
 dest=S/name
 if not dest.exists():dest.symlink_to(Path(spec['asset_root'])/name)
 assert dest.exists()
root=B/'assets/reference7009/lerobot-sim2real'
s=(R/'std_patch.py').read_text()
s=s.replace("STD['background_images_dir']['22']",repr(str(root/'test2017'))).replace("STD['table_texture_dir']['22']",repr(str(root/'wood_texture_650'))).replace('/home/lpy/lerobot-sim2real/greenscreen.png',str(B/'assets/greenscreen.png'))
(R/'std_patch.py').write_text(s)
env=dict(spec['required_environment'])
env.update(PYTHONPATH=':'.join(map(str,[W,R,S,B/'code/zz_env',B/'out/ops18/sapien301_from7001',root,B/'code/reference7009/Task-Studio'])),TMPDIR=str(W/'tmp'),XDG_CACHE_HOME=str(W/'cache'),MPLCONFIGDIR=str(W/'cache/mpl'),OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',WANDB_MODE='disabled')
env.pop('CLAUDE_ITER',None);env.pop('HOME_START_ITER',None)
(W/'ENV.json').write_text(json.dumps(env,indent=2))
c=json.loads((W/'CONTRACT.json').read_text())
budget={k+'_'+v:0 for k in ['training','evaluation','physical','main','critic','roi','optimizer'] for v in ['attempted','completed']}
budget.update(training_cap=c['training_steps'],evaluation_cap=len(c['eval_rounds'])*20480,optimizer_cap=c['iterations']*132)
budget['physical_cap']=budget['training_cap']+budget['evaluation_cap']
(W/'BUDGET.json').write_text(json.dumps(budget))
pins={str(f.relative_to(W)):hashlib.sha256(f.read_bytes()).hexdigest() for f in list(W.glob('*.py'))+list(R.glob('*.py'))+list(S.glob('*.py'))+[W/'CONTRACT.json',W/'ENV.json',S/'train_config.json',R/'std_camera_dr_v1.json']}
(W/'INPUT_PINS.json').write_text(json.dumps(pins,indent=2))
code="import os,sys;os.environ['STD_JSON_SHA256']='03e5d07d0ff61c835d843f5be514103df03ad83443fdb09cc9974f326cfa5c95';import std_patch,bilateral_grip_policy,home_task,pa_simple_grasp_reward,train;print(std_patch.config_from_v22()['background_images_dir'])"
res=subprocess.run([spec['python'],'-B','-c',code],cwd=str(W),env=dict(os.environ,**dict(env,CUDA_VISIBLE_DEVICES='')),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=90)
print(json.dumps(dict(workdir=str(W),rc=res.returncode,output=res.stdout.decode(errors='replace')[-1400:])));assert res.returncode==0

