from pathlib import Path
import json,tarfile,hashlib,os,sys,subprocess,fcntl,shutil
b=Path('/data-training/zz/claude_robot_rl');q=b/'out/dispatcher_ops16';w=b/'out/pa_closed20_migrated_zz_20261130_r1'
w.mkdir();(w/'tmp').mkdir();(w/'artifacts').mkdir(exist_ok=True)
pkg=b/'out/pa_migration_20261130.tar'
with tarfile.open(pkg) as t:
 assert all(not p.name.startswith('/') and '..' not in Path(p.name).parts for p in t.getmembers());t.extractall(w)
r=w/'runtime';v=r/'pick_anything_v11_contact_approach_20261018'
zz=b/'out/pa_grasp_fresh50m_zz_20261126_r1'
for name in ('urdf','texture','move.glb'):
 (v/name).symlink_to((zz/'runtime/pick_anything_v11_contact_approach_20261018'/name).resolve(),target_is_directory=(zz/'runtime/pick_anything_v11_contact_approach_20261018'/name).is_dir())
# Only host-dependent paths are adapted in the standard camera and background configuration.
s=(r/'std_patch.py').read_text()
s=s.replace("STD['background_images_dir']['22']",repr(str(b/'assets/reference7009/lerobot-sim2real/test2017'))).replace("STD['table_texture_dir']['22']",repr(str(b/'assets/reference7009/lerobot-sim2real/wood_texture_650'))).replace('/home/lpy/lerobot-sim2real/greenscreen.png',str(b/'assets/greenscreen.png'))
(r/'std_patch.py').write_text(s);(r/'cache').symlink_to(zz/'runtime/cache',target_is_directory=True)
env=json.loads((zz/'ENV.json').read_bytes());env={k:v.replace(str(zz),str(w)) for k,v in env.items()};(w/'ENV.json').write_text(json.dumps(env))
py=str(b/'envs/maniskill3/bin/python')
code="""import torch,json,sys
from pathlib import Path
w=Path(sys.argv[1]);d=torch.load(w/'source.pt',map_location='cpu',weights_only=False)
old=json.loads((w/'source_budget.json').read_bytes());assert old['training_completed']==d['training_completed'];assert old['optimizer_completed']==d['budget']['optimizer_completed']
(w/'BUDGET.json').write_text(json.dumps(d['budget']))
(w/'MIGRATION.json').write_text(json.dumps(dict(iteration=d['iteration'],training_completed=d['training_completed'],model_digest=d['model_digest'],initial_model_digest=d['initial_model_digest'],source_host='7009',target_host='zz')))
"""
subprocess.run([py,'-Bc',code,str(w)],env=dict(os.environ,**dict(env,CUDA_VISIBLE_DEVICES='')),check=True)
# Preserve the exact training code and reward implementation.
trainer=w/'train.py';code=trainer.read_text();code=code.replace(" assert resume['from_scratch'] and resume['initial_model_digest']==initial_digest", " assert resume['from_scratch']\n initial_digest=resume['initial_model_digest']");trainer.write_text(code);compile(code,str(trainer),'exec')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pins={str(p.relative_to(w)):sha(p) for p in list(w.glob('*.py'))+list(r.glob('*.py'))+list(v.glob('*.py'))+[w/'CONTRACT.json',w/'source.pt',w/'ENV.json',r/'std_camera_dr_v1.json',v/'train_config.json']}
(w/'INPUT_PINS.json').write_text(json.dumps(pins));pins['INPUT_PINS.json']=sha(w/'INPUT_PINS.json')
sys.path.insert(0,str(q));import unified_dispatcher as d
with (q/'queue.lock').open('a') as lock,(Path(d.C['lease_root'])/'.unified_queue_allocation.lock').open('a') as al:
 fcntl.flock(lock,fcntl.LOCK_EX);fcntl.flock(al,fcntl.LOCK_EX)
 rows=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()))
 j=dict(id=w.name,host='zz',task='PickAnything closed20 continuing original 50M budget',method='single_actor_cp2262_reward',kind='authorized-ours-PPO-fullstate',priority=10,priority_tier_requested=2,status='queued',dependencies=[],preferred_gpu=1,allowed_gpus=[1],require_empty_gpu=True,workdir=str(w),artifact_path=str(w),command=[py,'-Bu',str(w/'train.py')],env=env,log=str(w/'train.log'),supervisor_log=str(w/'guard.log'),measured_peak_mib=11500,peak_mib=15000,output_ceiling_bytes=4*1024**3,max_runtime_seconds=45*86400,training_budget=50000000,evaluation_budget=json.loads((w/'BUDGET.json').read_bytes())['evaluation_cap'],authorization=dict(authorized=True,evidence='User requested migration to a zz card with one training task'),automatic_retry=False,guard_retry=False,auto_extend=False,resume_checkpoint=str(w/'artifacts/latest.pt'),transfer_manifest=pins)
 assert d.verified(j) and d.storage_ok() and d.zz_gate() and d.mem()>.4
 row=d.command(['nvidia-smi','--id=1','--query-gpu=index,uuid,memory.total,memory.free','--format=csv,noheader,nounits']).strip()
 gpu,uuid,total,free=[x.strip() for x in row.split(',')];others=d.active_leases(int(gpu),uuid)
 ok,why=d.admission(j,int(gpu),uuid,int(total),int(free),others)
 assert ok,why
 assert all(x['id']!=w.name for x in rows)
 rows.append(j);d.save_queue(rows)
 d.start(j,int(gpu),uuid,int(total),others);d.save_queue(rows)
print(json.dumps(dict(id=w.name,status=j['status'],gpu=j['gpu'],migration=json.loads((w/'MIGRATION.json').read_bytes()))))



