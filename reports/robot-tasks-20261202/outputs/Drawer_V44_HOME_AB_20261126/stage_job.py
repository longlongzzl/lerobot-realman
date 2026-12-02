"""Stage the comparison in its own directory on zz. Never write to the reference checkpoint."""
import hashlib,io,json,sys,tarfile
from pathlib import Path
root=Path(__file__).resolve().parents[2]
local=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'tmp/drawer_grasp_restore_20261114'))
from drawer_zz_ssh import run,run_python
job=sys.argv[1]
assert job.startswith('drawer_v44_home_pair_20261126_r') and job.rsplit('r',1)[1].isdigit()
out='/data-training/zz/claude_robot_rl/out/'+job
frozen=root/'diagnostics/drawer_v44_frozen'
cached=root/'tmp/drawer_grasp_restore_20261114/p24_zz_source_readonly'
files={p.name:p for p in frozen.glob('*.py') if p.name.startswith(('drawer','wrist','posture','strict_'))}
files.update({'drawer_asset/'+p.name:p for p in (frozen/'drawer_asset').glob('*') if p.is_file()})
for name in ('learn','natural','physical','pipeline'):files[name+'.py']=local/(name+'.py')
files.update({'bank.npz':cached/'bank_validated.npz','qualified.json':cached/'RETURN_ONLY_POOL.json','GRIPPER_BOUNDS.json':cached/'GRIPPER_BOUNDS.json','safe_entry.py':cached/'safe_entry.py'})
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz') as ar:
    for name,p in files.items():ar.add(p,arcname=name)
r=run('zz-drawer','mkdir '+out+' && tar xzf - -C '+out,data=buf.getvalue());r.check_returncode()
code="""from pathlib import Path
import json,os,hashlib,shutil,subprocess
r=Path(OUT);b=r.parent.parent
old=r.parent/'drawer_p26_natural_grasp_20261125_r5'
env=json.loads((old/'RUNTIME_ENV.json').read_text())
env={k:v.replace(str(old),str(r)) for k,v in env.items()}
for n in ['tmp','cache']:(r/n).mkdir()
cfg=json.loads((old/'env_config.json').read_text());cfg={k:v for k,v in cfg.items() if k in ['background_images_dir','domain_randomization_config','greenscreen_overlay_path','sim_config','base_camera_settings','table_texture_dir']}
(r/'env_config.json').write_text(json.dumps(cfg,indent=2))
(r/'RUNTIME_ENV.json').write_text(json.dumps(env,indent=2))
ref=r.parent/'drawer_v44_p25_sensitivity_cpu_20261125/legacy.pt'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(ref)=='1e6c12cf96facc1a2ac3f5ae700a2dd9fa3cbf29c0052638133ef19c4f3f780c'
shutil.copyfile(ref,r/'legacy.pt')
py=str(b/'envs/maniskill3/bin/python')
z=subprocess.run([py,'-B','-c',"import learn,natural,physical,torch; p=learn.ReturnPolicy(); assert p.mean(torch.zeros(2,22)).shape==(2,8); print(physical.SHA)"],cwd=r,env={**os.environ,**env,'CUDA_VISIBLE_DEVICES':''},capture_output=True,text=True)
(r/'CPU_PREFLIGHT.json').write_text(json.dumps(dict(rc=z.returncode,out=z.stdout[-500:],err=z.stderr[-1500:])))
assert z.returncode==0,z.stderr
contract=dict(frozen_prefix_sha256=sha(ref),frontend='V44 original deterministic until physical release',experiment=['absolute','current_delta'],training_cap_per_arm=3145728,heldout_sources=[54,66],max_rounds=768,paired_training_seed=4431,native_seeds=[761101,761102])
(r/'RUN_CONTRACT.json').write_text(json.dumps(contract,indent=2))
manifest={str(p.relative_to(r)):sha(p) for p in r.rglob('*') if p.is_file() and not set(p.relative_to(r).parts)&{'cache','tmp','__pycache__'}}
(r/'SOURCE_MANIFEST.json').write_text(json.dumps(manifest,indent=2));print('verified',sha(r/'SOURCE_MANIFEST.json'),len(manifest))
""".replace('Path(OUT)','Path('+repr(out)+')')
r=run_python('zz-drawer',code.encode(),timeout=125)
print(r.returncode,r.stdout.decode(),r.stderr.decode(),flush=True);r.check_returncode()

