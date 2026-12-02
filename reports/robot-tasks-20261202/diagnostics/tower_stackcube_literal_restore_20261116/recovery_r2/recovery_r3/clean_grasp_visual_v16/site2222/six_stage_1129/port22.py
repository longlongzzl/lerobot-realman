from compare_platform import *
import copy,uuid
s,r,a=load('source_for_port')
t,q,b=load('inspect22_payload')
job='ours_tower_six_stage_contact_s1_22_20261130_r1'
work='/home/lpy/claude_exp/'+job
def port(x):
    return json.loads(json.dumps(x).replace(t['id'],job))
for k in ['queue','allowed_gpus','allowed_gpu_uuids','preferred_gpu','dispatcher_sha256','external_metadata_directories','external_metadata_paths','physx_shared_library','native_environment','queue_environment']:
    s[k]=port(t[k])
nonce=uuid.uuid5(uuid.NAMESPACE_URL,work).hex
s.update(id=job,workdir=work,nonce=nonce,checkpoint=work+'/artifacts/inputs/phase_handoff_step0.pt')
for k in ('allowed_gpus','preferred_gpu','command','log','supervisor_log','resume_checkpoint','env'):
    r[k]=port(q[k])
r.update(id=job,workdir=work)
for env in (s['native_environment'],s['queue_environment'],r['env']):
    env['TOWER_LONG_NONCE']=nonce
for k in ['site_entry.py','physx_readonly_runtime.py','TRAIN_ENV.json']:
    a[k]=b[k]
a['verify_reference_ppo.py']=a['verify_reference_ppo.py'].replace(b'/data4/py/codex_tower_phase_handoff_s1_2222_20261123_r3',t['workdir'].encode())
for k,v in s['policy_source'].items():assert hashlib.sha256(a[k]).hexdigest()==v
guard=a['site_entry.py'].decode()
for k in ('TOWER_LONG_NONCE','STACK_GRIPPER'):
    print(k,r['env'].get(k))
cp='artifacts/inputs/phase_handoff_step0.pt'
a[cp]=(d/'../../transport_research_20261122/phase_handoff_candidate'/cp).read_bytes()
assert hashlib.sha256(a[cp]).hexdigest()==s['checkpoint_sha256']
del s['payload_pins'],r['transfer_manifest']
payload=base64.b64encode(zlib.compress(json.dumps({n:base64.b64encode(v).decode() for n,v in a.items()}).encode())).decode()
src=(d/'stage.py').read_text('utf8')
body=src[src.index('def sha(b):'):].replace('ops14c_dispatcher','unified_dispatcher')
i=body.index('instrument=Path(');j=body.index('init=Path(',i)
body=body[:i]+"""with (Q/'queue.jsonl').open() as f:
    record=next(rec for rec in map(json.loads,f) if rec['id']==parent.name)
assert record['status']=='completed' and record['exit_code']==0
ref=dict(ROW['resource_reference'],execution_site='22',same_site_reference=record['id'],same_site_peak_mib=record.get('observed_peak_mib'))
ROW.update(resource_reference=ref, measured_peak_mib=max(ROW['measured_peak_mib'],int(record.get('observed_peak_mib') or 0)))
SPEC['resource_reference']=ref
"""+body[j:]
body=body.replace("'TRAIN_ENV.json','model_runtime.py','actor_target_roles.py','actor_release_roles.py','reference_role_training.py'","'TRAIN_ENV.json'")
header="from pathlib import Path\nimport hashlib,base64,zlib,json,os,subprocess,sys\n"
header+='Q=Path(%r); WORK=Path(%r); PY=%r; JOB=%r; parent=Path(%r)\n'%(s['queue'],work,r['command'][0],job,t['workdir'])
header+='SPEC=%r\nROW=%r\nBLOB=%r\n'%(s,r,payload)
(d/'stage22.py').write_text(header+body,'utf8')
code=(d/'queue.py').read_text('utf8')
oldw=load('source_for_port')[0]['workdir']
code=code.replace(oldw,work).replace('ours_tower_six_stage_contact_s1_2222_20261129_r3',job).replace('/data4/py/claude_queue',s['queue']).replace('ops14c_dispatcher','unified_dispatcher').replace('[1, 3, 4, 5, 6, 7]','[0, 1]').replace('8985d05151002d541dda891d84622d144e94f3510c631e04f82d82c2d2e4e26a',s['dispatcher_sha256'])
i=code.index('before=');j=code.index("assert spec['policy_source']",i)
code=code[:i]+"bridge_sha="+repr(s['policy_source']['action_domain_training_bridge.py'])+"\nassert all(hashlib.sha256((WORK/k).read_bytes()).hexdigest()==v for k,v in spec['policy_source'].items())\n"+code[j:]
i=code.index("status = 'occupied'")
old=(d/'../../transport_research_20261122/phase_handoff_candidate/queue_named_22.py').read_text('utf8')
tail=old[old.index("status='occupied'"):]
code=code[:i]+"import subprocess\nw=WORK;q=QUEUE;job=JOB;d=dispatcher;s=spec;r=row;site='22';reserve_video=False\n"+tail
(d/'queue22.py').write_text(code,'utf8')
print('files',len(a),'host',work)

