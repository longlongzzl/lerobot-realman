"""Stage and register an isolated H3C job against verified native PPO sources."""
import ast
import io
import sys
import tarfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
sys.path.insert(0,str(PROJECT/'tmp/drawer_grasp_restore_20261114'))
from drawer_zz_ssh import run,run_python

mode=sys.argv[1]
assert mode in ('verify','train')
revision=next((x for x in sys.argv[2:] if x.startswith('r') and x[1:].isdigit()),'r1')
job='drawer_h3c_rounded_'+mode+'_20261201_'+revision
probe=next((x.split('=')[1] for x in sys.argv if x.startswith('--probe=')),'drawer_h3c_rounded_verify_20261201_r3')
assert probe.startswith('drawer_h3c_rounded_verify_20261201_r') and probe.rsplit('r',1)[1].isdigit()
budget=13107200 if mode=='train' else 0

def remote(s):
    z=run_python('zz-drawer',s.encode(),timeout=180)
    print(z.stdout.decode(errors='replace'),z.stderr.decode(errors='replace'),flush=True)
    z.check_returncode()

if '--register-only' not in sys.argv:
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w:gz') as tar:
        for name in ['drawer_asset','dimensions.json','print_mass_kg.json','printed_mass.py','h3c_env.py','verify_geometry.py','h3c_train.py','rounded_reward.py','reward_audit.py']:
            tar.add(HERE/name,arcname=name)
    run('zz-drawer','mkdir /data-training/zz/claude_robot_rl/out/'+job+' && tar xzf - -C /data-training/zz/claude_robot_rl/out/'+job,data=buf.getvalue()).check_returncode()
    remote('JOB='+repr(job)+'\nVERIFY='+repr(mode=='verify')+'\nBUDGET='+str(budget)+'\nPROBE='+repr(probe)+'\n'+"""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,statistics,zipfile
out=Path('/data-training/zz/claude_robot_rl/out')
r=out/JOB;parent=out/'drawer_fresh_train_20261201_r2'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((parent/'SOURCE_MANIFEST.json').read_text())
for name,h in manifest.items():
    if name in ('CPU_PREFLIGHT.json','RUNTIME_ENV.json','RUN_CONTRACT.json','grasp_practice.json','bank_all_qualified.json','bank.npz') or name.startswith('drawer_asset/'):continue
    assert sha(parent/name)==h
    shutil.copyfile(parent/name,r/name)
def change(name,old,new):
    f=r/name;s=f.read_text();assert old in s,(name,old);f.write_text(s.replace(old,new))
for name in ('physical.py','drawer_ppo_v24.py','drawer_ppo_impl_v24.py'):
    change(name,'RM75OpenUpperDrawer-v24','RM75H3CHighSidedDrawer-v0')
change('geometry.py','(handle @ np.array([0., .0275, .02485, 1.]))[:3]','b._get_handle_query_pos()[0].cpu().numpy()')
change('physical.py','(-.0595,.0595),(0.,.1085),(0.,.112)','(-.155,.155),(-.065,.085),(0.,.192)')
sf=r/'scene.py';src=sf.read_text()
lo=src.index('                root=art.root');hi=src.index('                for link in art.links:',lo)
sf.write_text('from printed_mass import set_link_masses, TOTAL_KG'+chr(10)+src[:lo]+'                set_link_masses(art)'+chr(10)+src[hi:])
change('scene.py','-mass)<1e-4','-TOTAL_KG)<1e-4')
change('scene.py','width=224,height=160','width=480,height=336')
change('fresh.py','free_cabinet(5.)','free_cabinet(sum(read("print_mass_kg.json").values())+read("dimensions.json")["simulation_ballast_kg"])')
change('fresh.py',"cfg['max_episode_steps']=320","cfg['max_episode_steps']=480")
change('fresh.py','num_eval_steps=320','num_eval_steps=480')
runtime={k:v.replace(str(parent),str(r)) for k,v in json.loads((parent/'RUNTIME_ENV.json').read_text()).items()}
(r/'tmp').mkdir();(r/'cache').mkdir();(r/'RUNTIME_ENV.json').write_text(json.dumps(runtime,indent=2))
contract=dict(job=JOB,asset='h3c_high_sided_rounded_v2',env_id='RM75H3CHighSidedDrawer-v0',training_cap_per_arm=BUDGET,
              checkpoint=None,random_initialization=True,objective='stable_grasp',approach_reward='v44_native_pregrasp',
              initial_jaw_drive_rad=None,absolute_gripper=True,cabinet_mass_kg=sum(json.loads((r/'print_mass_kg.json').read_text()).values())+json.loads((r/'dimensions.json').read_text())['simulation_ballast_kg'],hold_controls=20,tcl_weight=0,
              physics_seeded=True,asset_sha256={f.name:sha(f) for f in (r/'drawer_asset').iterdir()})
if VERIFY:
    # Physical reads the bank on construction; the probe populates it only with new grasps.
    with zipfile.ZipFile(r/'bank.npz','w'):pass
else:
    v=out/PROBE;assert (v/'COMPLETED.json').is_file()
    assert all(sha(f)==sha(v/'drawer_asset'/f.name) for f in (r/'drawer_asset').iterdir())
    assert all(sha(r/f)==sha(v/f) for f in ['scene.py','physical.py','dimensions.json','printed_mass.py','print_mass_kg.json','h3c_env.py','geometry.py'])
    reports=json.loads((v/'geometry_results.json').read_text())
    assert any(row['clean_open60'] and row['clean_hold_controls']>=20 for row in reports)
    shutil.copyfile(v/'validated_bank.npz',r/'bank.npz')
    groups=[];gaps=[]
    for row in reports:
        groups.extend(row['qualified'])
        if 1 in row['qualified']:
            trace=json.loads((v/('trace_'+str(row['seed'])+'.json')).read_text())
            gaps.extend(t['gap'] for t in trace if t['phase']=='close' and t['streak']>=20)
    ids={k:[i for i,g in enumerate(groups) if g==v] for k,v in [('held',1),('ready_unheld',3),('opened_held',2)]}
    assert ids['held'] and ids['ready_unheld'] and gaps
    ids['measured_hold_gap_m']=statistics.median(gaps)
    (r/'grasp_practice.json').write_text(json.dumps(ids,indent=2))
    (r/'bank_all_qualified.json').write_text(json.dumps({'qualified_indices':list(range(len(groups)))}))
    contract.update(geometry_evidence=PROBE,bank_sha256=sha(r/'bank.npz'),practice_controls={'near':64,'held':192,'opened_held':96},natural_controls=480,
                    policy_objective='clean_bilateral_hold_then_pull_then_release_and_withdraw')
(r/'RUN_CONTRACT.json').write_text(json.dumps(contract,indent=2))
script='verify_geometry.py' if VERIFY else 'h3c_train.py'
change('pipeline.py',"'fresh.py'",repr(script))
py=out.parent/'envs/maniskill3/bin/python'
ck='import verify_geometry,h3c_train; from physical import ENV; import gymnasium as gym; assert gym.spec(ENV).entry_point'
if not VERIFY:ck+='; import fresh; fresh.install_native_ppo_hooks(); assert fresh.make_args().checkpoint is None'
z=subprocess.run([str(py),'-B','-c',ck],cwd=r,env={**os.environ,**runtime,'CUDA_VISIBLE_DEVICES':''},capture_output=True,text=True)
print(z.stderr[-1100:]);assert z.returncode==0
if not VERIFY:
    z=subprocess.run([str(py),'-B','reward_audit.py',str(v)],cwd=r,env={**os.environ,**runtime,'CUDA_VISIBLE_DEVICES':''},capture_output=True,text=True)
    print(z.stdout[-1900:],z.stderr[-1100:]);assert z.returncode==0
(r/'CPU_PREFLIGHT.json').write_text(json.dumps({'rc':0,'entry':script}))
manifest={str(f.relative_to(r)):sha(f) for f in r.rglob('*') if f.is_file() and not set(f.relative_to(r).parts)&{'cache','tmp','__pycache__'}}
(r/'SOURCE_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
""")
archive=PROJECT/'outputs/Drawer_V44_HOME_AB_20261126/register_job.py'
script=next(ast.literal_eval(n.value) for n in ast.parse(archive.read_text(encoding='utf-8')).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='script')
edits={"contract['training_cap_per_arm']==3145728":f"contract['training_cap_per_arm']=={budget}",
       'drawer_v44_frozen_front_home_pair':'drawer_h3c_rounded_'+mode,
       'postrelease_action_ppo_absolute_vs_measured_delta':'h3c_clean_grasp_'+mode,
       'training_budget=2*3145728':'training_budget='+str(budget),
       'adam_budget=2*768*48':'adam_budget='+str(640*128 if budget else 0),
       'evaluation_budget=350000':'evaluation_budget='+str(32*480*12 if budget else 9600),
       'setup_budget=1600000':'setup_budget='+str(4000000 if budget else 2000),
       'max_runtime_seconds=14*3600':'max_runtime_seconds='+str((288 if budget else 2)*3600),
       '512*1024**2':str((2048 if budget else 256)*1024**2),
       "root/'absolute.pt'":"root/'latest.pt'" if budget else "root/'geometry_results.json'"}
if not budget:edits["kind='authorized-ours-PPO'"]="kind='authorized-ours-evaluation'"
for a,b in edits.items():
    assert script.count(a)==1,a
    script=script.replace(a,b)
# The archived PA registrar additionally requires output receipts for unrelated
# jobs. The live dispatcher uses that check only for its PA_IDS; this Drawer job
# uses normal shared admission and reserves its own complete output workdir.
lo=script.index('  active={');hi=script.index('  admissions=[]',lo)
script=script[:lo]+"""  assert ID not in d.PA_IDS and d.storage_ok()
  assert shutil.disk_usage(root).free >= row['output_ceiling_bytes'] + 2000000000
"""+script[hi:]
remote('ID='+repr(job)+'\n'+script)
