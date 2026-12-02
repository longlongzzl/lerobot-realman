"""Rebind the tested cold v5 release to ZZ's existing runtime and empty-GPU queue."""
import base64, hashlib, json, uuid, zlib
from pathlib import Path
from compare_carry_train_sites import get
from inspect_carry_train_pack import unpack

root=Path(__file__).resolve().parent
archive=Path('D:/codex_project/机器人/diagnostics/stack_deploy_20261031')
site=json.loads((archive/'inspect_red_center_zz_site_zz.json').read_bytes())['data']
template,files=get('stage_red_center22')
s,r=template['SPEC'],template['ROW']
parent=site['parent']
job='ours_tower_red_center_distance_s1_zz_20261202_r1'
work=parent.rsplit('/',1)[0]+'/'+job
nonce=uuid.uuid5(uuid.NAMESPACE_URL,work).hex
def adapt(obj):
    return json.loads(json.dumps(obj).replace(site['spec']['id'],job).replace(site['spec']['nonce'],nonce))
for k in ('queue','allowed_gpus','allowed_gpu_uuids','preferred_gpu','external_metadata_directories',
          'external_metadata_paths','physx_shared_library','native_environment','queue_environment'):
    s[k]=adapt(site['spec'][k])
s.update(id=job,workdir=work,nonce=nonce,checkpoint=work+'/artifacts/inputs/phase_handoff_step0.pt',dispatcher_sha256=site['dispatcher'])
for k in ('command','resume_checkpoint','env','allowed_gpus','preferred_gpu','log','supervisor_log'):
    r[k]=adapt(site['row'][k])
r.update(id=job,workdir=work)
for env in (s['queue_environment'],s['native_environment'],r['env']):
    env['TOWER_LONG_NONCE']=nonce
r['require_empty_gpu']=False
r['resource_reference'].update(execution_site='zz',only_empty_card=False,v5_7001_observed_peak_mib=6799)
s['resource_reference']=r['resource_reference']
files['site_entry.py']=(root/'zz_pair_entry.py').read_bytes()
files['physx_readonly_runtime.py']=site['physx'].encode()
paths=('table_texture_dir','background_images_dir','greenscreen_overlay_path')
base_env=json.loads(files['TRAIN_ENV.json'])
zz_env=json.loads(site['env'])
assert {k:v for k,v in zz_env.items() if k not in paths}=={k:v for k,v in base_env.items() if k not in paths}
assert site['guard'] in files['long_entry.py'].decode() and site['torch']=='2.6.0+cu124'
assert hashlib.sha256(files['TRAIN_CONFIG.json']).hexdigest()==site['args_sha']
files['TRAIN_ENV.json']=site['env'].encode()
files['verify_reference_ppo.py']=files['verify_reference_ppo.py'].replace(b'/home/lpy/claude_exp/ours_tower_camera_boxes_s1_22_20261122',parent.encode())
base=unpack('stage_red_center22')
body=base[base.index('def sha(b):'):]
start=body.index("with (Q/'queue.jsonl').open() as f:")
end=body.index("init=Path(", start)
body=body[:start]+body[end:]
body=body.replace("assert list(counts.values())==[40670,647]", "assert list(counts.values())==[40670,647]")
assert '/home/lpy/' not in body and '/home/lpy/' not in json.dumps((s,r))
blob=base64.b64encode(zlib.compress(json.dumps({k:base64.b64encode(v).decode() for k,v in files.items()}).encode())).decode()
prefix=base[:base.index('Q=Path')]
source=prefix+f'Q=Path({s["queue"]!r}); WORK=Path({work!r}); PY={r["command"][0]!r}; JOB={job!r}; parent=Path({parent!r})\nSPEC={s!r}\nROW={r!r}\nBLOB={blob!r}\n'+body
compile(source,'stage_red_center_zz','exec')
payload=base64.b64encode(zlib.compress(source.encode()))
wrapper=f"import base64,zlib,subprocess,sys\nraise SystemExit(subprocess.run([{r['command'][0]!r},'-B','-'],input=zlib.decompress(base64.b64decode({payload!r}))).returncode)\n"
(root/'stage_red_center_zz.py').write_text(wrapper,'utf8')
