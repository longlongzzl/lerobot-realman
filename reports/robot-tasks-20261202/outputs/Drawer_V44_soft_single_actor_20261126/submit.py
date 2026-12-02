from pathlib import Path
import hashlib,io,json,tarfile,sys
root=Path(__file__).resolve().parents[2];local=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'tmp/drawer_grasp_restore_20261114'));from drawer_zz_ssh import run,run_python
job,kind=sys.argv[1:3]
assert job.startswith(('drawer_v44_soft_','drawer_historical_')) and job.replace('_','').isalnum() and kind in ('probe','train','eval','cabinet','rail','arm','arm_envelope','arm_endpull','v42','historical')
remote='/data-training/zz/claude_robot_rl/out/'+job
contact_audit='--contact-audit' in sys.argv[3:]
assert not contact_audit or kind=='historical'
files=['scene.py','evaluate_actor.py','arm_execution.py']
if kind=='train':files.append('finetune.py')
if kind=='eval':files.append('evaluate_tail.py')
if kind in ('cabinet','rail'):files.append('cabinet_test.py')
if kind=='rail':files.append('rail_force.py')
if kind in ('arm','arm_envelope','arm_endpull','v42'):files.append('arm_tail.py')
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz') as ar:
 for n in files:ar.add(local/n,arcname=n)
 if kind=='historical':
  archive=local.parent/'Drawer_V3_V33_最佳权重评估_20261127'
  for name in ('v3','v33','selection.json','native_eval.py'):ar.add(archive/name,arcname=name)
  if contact_audit:
   from xml.etree import ElementTree as ET
   posts=root/'generated_tasks/open_upper_drawer_v16_crossbar_contact/drawer_asset'
   native=archive/'v3/drawer_asset'
   assert all((posts/p.name).read_bytes()==p.read_bytes() for p in native.glob('*.stl'))
   def signature(e):return e.tag,e.attrib,tuple(signature(c) for c in e)
   before=ET.parse(native/'drawer.urdf').getroot();after=ET.parse(posts/'drawer.urdf').getroot()
   assert [signature(e) for e in before]==[signature(e) for e in after if 'handle_post' not in e.get('name','')]
   ar.add(posts/'drawer.urdf',arcname='v3/drawer_asset/with_posts.urdf')
   ar.add(archive/'contact_probe.py',arcname='contact_probe.py')
 if kind=='v42':ar.add(local.parent/'Drawer_V42_evaluation_20261127/v42_final.pt',arcname='v42_final.pt')
 if kind=='train':ar.add(root/'tmp/drawer_grasp_restore_20261114/p24_zz_source_readonly/BANK_QUALIFIED.json',arcname='bank_all_qualified.json')
register_only='--register-only' in sys.argv[3:]
opened_replay='--opened-replay' in sys.argv[3:]
assert not opened_replay or kind=='v42'
checkpoint_round=int(sys.argv[sys.argv.index('--round')+1]) if '--round' in sys.argv else 256
assert checkpoint_round in (32,128,256)
resuming='--resume-staging' in sys.argv
if resuming:
 assert not register_only and kind=='eval'
 hashes={n:hashlib.sha256((local/n).read_bytes()).hexdigest() for n in files}
 checks="from pathlib import Path\nimport hashlib\nw=Path("+repr(remote)+")\nassert w.is_dir() and not any((w/n).exists() for n in ('SOURCE_MANIFEST.json','REGISTERED.json','STARTED.json','COMPLETED.json','pipeline.py'))\nassert all(hashlib.sha256((w/n).read_bytes()).hexdigest()==h for n,h in "+repr(hashes)+".items())"
 run_python('zz-drawer',checks.encode()).check_returncode()
elif not register_only:
 z=run('zz-drawer','mkdir '+remote+' && tar xzf - -C '+remote,data=buf.getvalue());z.check_returncode()
stage="""from pathlib import Path
import hashlib,json,os,shutil,subprocess
from zipfile import ZipFile
r=Path(WORK); parent=r.parent/'drawer_v44_home_pair_20261126_r1';base=r.parent.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((parent/'SOURCE_MANIFEST.json').read_text())
for f,h in manifest.items():
 if f.endswith('.py') and f not in ('pipeline.py','natural.py') or f.startswith('drawer_asset/') or f in ('bank.npz','qualified.json','GRIPPER_BOUNDS.json','env_config.json','legacy.pt'):
  p=parent/f;assert sha(p)==h;(r/f).parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(p,r/f)
for v in ('absolute','current_delta'):
 shutil.copyfile(parent/(v+'.pt'),r/('old_'+v+'.pt'))
env={k:v.replace(str(parent),str(r)) for k,v in json.loads((parent/'RUNTIME_ENV.json').read_text()).items()}
for n in ('cache','tmp'):(r/n).mkdir(exist_ok=True)
(r/'RUNTIME_ENV.json').write_text(json.dumps(env,indent=2))
tasks=[['evaluate_actor.py','--tag','free_before','--policies','passive','assisted_current_delta','assisted_absolute','base_current_delta','base_absolute']] if KIND=='probe' else [['finetune.py'],['evaluate_actor.py','--tag','free_after','--policies','ft_current_delta','ft_absolute']]
if KIND=='eval':
 previous=r.parent/'drawer_v44_soft_train_20261126_r2'
 assert json.loads((previous/'health.jsonl').read_text().splitlines()[-1])['round']>=CHECK_ROUND
 if CHECK_ROUND==256:assert (previous/'development_256.json').exists()
 for variant in ('absolute','current_delta'):
  f=variant+'_actor_r'+str(CHECK_ROUND)+'.pt'
  if CHECK_ROUND==256:
   def members(path):
    with ZipFile(path) as archive:return {n.split('/',1)[1]:hashlib.sha256(archive.read(n)).hexdigest() for n in archive.namelist()}
   assert members(previous/f)==members(previous/(variant+'_actor.pt'))
  shutil.copyfile(previous/f,r/f);assert sha(r/f)==sha(previous/f)
 assert sha(r/'legacy.pt')==sha(previous/'legacy.pt') and sha(r/'scene.py')==sha(previous/'scene.py')
 tasks=[['evaluate_tail.py']]
if KIND in ('cabinet','rail'):
 previous=r.parent/'drawer_v44_soft_train_20261126_r2'
 assert (previous/'COMPLETED.json').is_file() and sha(previous/'legacy.pt')==sha(r/'legacy.pt')
 weight=previous/'current_delta_actor_r256.pt';shutil.copyfile(weight,r/'comparison_current_delta.pt')
 assert sha(weight)==sha(r/'comparison_current_delta.pt')
 tasks=[['rail_force.py' if KIND=='rail' else 'cabinet_test.py']]
if KIND=='arm':
 tasks=[['arm_tail.py','fixed'],['arm_tail.py','free']]
if KIND=='historical':
 selection=json.loads((r/'selection.json').read_text())
 tasks=[]
 for model in ('v3','v33'):
  assert sha(r/model/'policy.pt')==selection[model]['sha256']
  preflight=subprocess.run([str(base/'envs/maniskill3/bin/python'),'-B','native_eval.py',model,'--preflight'],cwd=r,env={**os.environ,**env,'CUDA_VISIBLE_DEVICES':''},capture_output=True,text=True)
  assert preflight.returncode==0,preflight.stderr[-2200:]
  tasks.append(['native_eval.py',model])
 if CONTACT_AUDIT:tasks=[['native_eval.py','v3',v] for v in ('native','posts')]
if KIND=='v42':
 assert sha(r/'v42_final.pt')=='26153c4162b6498caaf1130386a16b8bb32883925caa0d244ba981245836a734'
 tasks=[['arm_tail.py',scene,'v42'] for scene in ('fixed','free')]
 if OPENED_REPLAY:tasks=[['arm_tail.py','free','v42','replay4']]
if KIND in ('arm_envelope','arm_endpull'):
 previous=r.parent/'drawer_v44_soft_arm_motion_20261127_r1'
 assert sha(previous/'legacy.pt')==sha(r/'legacy.pt')
 bounds=previous/'arm_bounds.json'
 assert json.loads(bounds.read_text())['calibration_seeds']==[762201,762202]
 shutil.copyfile(bounds,r/bounds.name);assert sha(bounds)==sha(r/bounds.name)
 tasks=[['arm_tail.py','free_endpull' if KIND=='arm_endpull' else 'free_envelope']]
(r/'pipeline.py').write_text("from pathlib import Path\\nimport subprocess,sys,time,json\\nw=Path(__file__).resolve().parent\\nwith (w/'STARTED.json').open('x') as f:json.dump({'time':time.time()},f)\\nfor script,*a in "+repr(tasks)+":\\n subprocess.run([sys.executable,'-B','-u',str(w/'safe_entry.py'),str(w/script),*a],cwd=w,check=True)\\n(w/'COMPLETED.json').write_text(json.dumps({'time':time.time()}))\\n")
(r/'RUN_CONTRACT.json').write_text(json.dumps(dict(kind=KIND,weight=sha(r/'legacy.pt'),mass_kg=5,table_mu=.5,single_actor=True,training_cap_per_arm=3145728 if KIND=='train' else 0,evaluated_round=CHECK_ROUND if KIND=='eval' else None),indent=2))
if KIND=='cabinet':
 (r/'RUN_CONTRACT.json').write_text(json.dumps(dict(kind='frozen_policy_cabinet_evaluation',weight=sha(r/'legacy.pt'),tuned_weight=sha(r/'comparison_current_delta.pt'),mass_kg=[1,5,15],larger_mass_kg=[5,15],table_mu=.5,seeds=[761101,761102],training_cap_per_arm=0,evaluation_steps=230400),indent=2))
 assert 5*2*3*32*240==230400
if KIND=='rail':
 (r/'RUN_CONTRACT.json').write_text(json.dumps(dict(kind='frozen_policy_rail_force_evaluation',weight=sha(r/'legacy.pt'),tuned_weight=sha(r/'comparison_current_delta.pt'),mass_kg=5,table_mu=.5,profiles=['native','easy','friction','damped'],seeds=[761101,761102],training_cap_per_arm=0,policy_evaluation_steps=184320,bench_physics_steps_upper_bound=160000),indent=2))
if KIND=='arm':
 (r/'RUN_CONTRACT.json').write_text(json.dumps(dict(kind='v44_arm_motion_evaluation',weight=sha(r/'legacy.pt'),training_cap_per_arm=0,calibration_seeds=[762201,762202],eval_seeds=[761101,761102],native_horizon=120,stress_horizon=240,evaluation_steps=69120),indent=2))
if KIND in ('arm_envelope','arm_endpull'):
 (r/'RUN_CONTRACT.json').write_text(json.dumps(dict(kind=KIND,weight=sha(r/'legacy.pt'),bounds_sha=sha(r/'arm_bounds.json'),training_cap_per_arm=0,eval_seeds=[761101,761102],evaluation_steps=15360),indent=2))
if KIND=='v42':
 (r/'RUN_CONTRACT.json').write_text(json.dumps(dict(kind='v42_frozen_evaluation',weight=sha(r/'v42_final.pt'),reference=sha(r/'legacy.pt'),scenes=['fixed','free_5kg'],environment='V44 reference',eval_seeds=[761101,761102],lanes=32,native_horizon=120,extended_horizon=240,control_hz=20,training_cap_per_arm=0,evaluation_steps=30720),indent=2))
 if OPENED_REPLAY:
  path=r/'RUN_CONTRACT.json'; contract=json.loads(path.read_text())
  contract.update(kind='v42_record_opened_episode',scenes=['free_5kg'],eval_seeds=[761101],recorded_lane=4,evaluation_steps=7680)
  path.write_text(json.dumps(contract,indent=2))
imports={'train':',finetune','eval':',evaluate_tail','cabinet':',cabinet_test','rail':',rail_force','probe':'','arm':',arm_tail','arm_envelope':',arm_tail','arm_endpull':',arm_tail'}
imports['v42']=',arm_tail'
if KIND=='historical':
 (r/'RUN_CONTRACT.json').write_text(json.dumps(dict(kind='historical_drawer_frozen_evaluation',weights={m:selection[m]['sha256'] for m in selection},seeds=[761101,761102],lanes=32,horizon=120,training_cap_per_arm=0,evaluation_steps=15360),indent=2))
 imports['historical']=''
 if CONTACT_AUDIT:
  path=r/'RUN_CONTRACT.json';doc=json.loads(path.read_text())
  doc.update(kind='v3_grasp_contact_audit',geometries=['native','posts'],force_threshold_n=.05,physics_hz=100,compared_video_seed_and_lane=[761101,1])
  path.write_text(json.dumps(doc,indent=2))
z=subprocess.run([str(base/'envs/maniskill3/bin/python'),'-B','-c','import scene,evaluate_actor'+imports[KIND]],cwd=r,env={**os.environ,**env,'CUDA_VISIBLE_DEVICES':''},capture_output=True,text=True);print(z.stderr[-900:]);assert z.returncode==0
(r/'CPU_PREFLIGHT.json').write_text(json.dumps({'rc':0}))
manifest={str(f.relative_to(r)):sha(f) for f in r.rglob('*') if f.is_file() and not set(f.relative_to(r).parts)&{'cache','tmp','__pycache__'}}
(r/'SOURCE_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
"""
if not register_only:
 z=run_python('zz-drawer',('WORK='+repr(remote)+'\nKIND='+repr(kind)+'\nOPENED_REPLAY='+repr(opened_replay)+'\nCONTACT_AUDIT='+repr(contact_audit)+'\nCHECK_ROUND='+repr(checkpoint_round)+'\n'+stage).encode(),timeout=180);print(z.stdout.decode(),z.stderr.decode());z.check_returncode()
source=(local.parent/'Drawer_V44_HOME_AB_20261126/register_job.py').read_text()
from ast import parse,Assign,literal_eval
script=next(literal_eval(n.value) for n in parse(source).body if isinstance(n,Assign) and getattr(n.targets[0],'id','')=='script')
script=script.replace("contract['training_cap_per_arm']==3145728","contract['training_cap_per_arm']=="+str(3145728 if kind=='train' else 0)).replace("training_budget=2*3145728","training_budget="+str(6291456 if kind=='train' else 0)).replace('drawer_v44_frozen_front_home_pair','drawer_freestanding_single_policy_'+kind).replace('postrelease_action_ppo_absolute_vs_measured_delta','v44_gentle_single_actor_'+kind).replace("resume_checkpoint=str(root/'absolute.pt')","resume_checkpoint=str(root/'absolute_actor.pt')").replace('512*1024**2','800*1024**2')
# Recover declared disk ceilings for running jobs from their canonical queue rows.
if kind in ('cabinet','rail','arm','arm_envelope','arm_endpull','v42','historical'):
 eval_budget={'cabinet':230400,'rail':344320,'arm':69120,'arm_envelope':15360,'arm_endpull':15360,'v42':30720,'historical':15360}[kind]
 if opened_replay:eval_budget=7680
 script=script.replace("kind='authorized-ours-PPO'","kind='authorized-ours-evaluation'").replace('adam_budget=2*768*48','adam_budget=0').replace('evaluation_budget=350000','evaluation_budget='+str(eval_budget)).replace("resume_checkpoint=str(root/'absolute_actor.pt')","resume_checkpoint=str(root/'legacy.pt')")
# This only fills missing accounting records, retaining their existing allowance.
if kind=='v42':
 script=script.replace("resume_checkpoint=str(root/'legacy.pt')","resume_checkpoint=str(root/'v42_final.pt')").replace("v44_gentle_single_actor_v42","v42_deterministic_native_actions")
if kind=='historical':
 script=script.replace("resume_checkpoint=str(root/'legacy.pt')","resume_checkpoint=str(root/'v3/policy.pt')").replace('v44_gentle_single_actor_historical','native_v3_v33_frozen_deterministic')
before_sizes="  sizes={k:usage(Path(records[k]['workdir']))"
account='''  for jid in active:
   if jid in records and records[jid].get('evidence'):continue
   declared=[x for x in rows if x['id']==jid and x['status']=='running']
   assert len(declared)==1,(jid,'missing canonical running row')
   entry=declared[0]; ceiling=entry.get('output_ceiling_bytes'); path=Path(entry['workdir']).resolve()
   assert isinstance(ceiling,int) and ceiling>0 and path.parent==root.parent and path.is_dir()
   if jid in records:assert records[jid].get('ceiling_bytes')==ceiling
   records[jid]=dict(workdir=str(path),ceiling_bytes=ceiling,evidence=str(qp)+'#'+jid,status='as_declared_in_running_queue_row')
'''
assert before_sizes in script
script=script.replace(before_sizes,account+before_sizes)
z=run_python('zz-drawer',('ID='+repr(job)+'\n'+script).encode(),timeout=150);print(z.stdout.decode(),z.stderr.decode());z.check_returncode()

