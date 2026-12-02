from pathlib import Path
import hashlib,json
base=Path('/data4/py/codex_tower_released_stack_roles_ref095_s1_2222_20261126_r1')
spec=json.loads((base/'LONG_SPEC.json').read_bytes())
row=json.loads((base/'row.json').read_bytes())
pins=json.loads((base/'SOURCE_SHA256.json').read_bytes())
sources={}
for n in ('long_entry.py','site_entry.py','action_domain_training_bridge.py','native_phase_preflight.py','native_reference_gate.py','model_runtime.py','verify_failure.py','verify_transport_cpu.py','verify_reference_ppo.py','full_task_contract.py'):
    if n not in pins:continue
    p=base/n
    assert hashlib.sha256(p.read_bytes()).hexdigest()==pins[n]
    lines=[x.strip()[:360] for x in p.read_text().splitlines() if any(k in x for k in ('REWARD','reward_version','same_reward','_elapsed_steps','StackCubeTwoPlacements','CPU_ONLY','assert env','assert (root','error_'))]
    sources[n]=lines
print(json.dumps(dict(spec_fields=sorted(spec.keys()),row_fields=sorted(row.keys()),sources=sources,
    files={k:v for k,v in pins.items() if k in sources},resource=row.get('resource_reference'),sizes={k:spec[k] for k in ('artifact_cap_bytes','metadata_cap_bytes','original_training_cap')},
    version={k:spec[k] for k in spec if 'reward' in k or 'method' in k},
    source_metadata={k:spec[k] for k in ('source_sha256','learning_source_sha256','current_factory_sha256','policy_source','readonly_links')},
    nonce_env={k:sorted(v) for k,v in [('spec',spec['queue_environment']),('row',row['env'])] if v},
    fixture_contents=(base/'native_phase_preflight.py').read_text()[:1400],
    native_version=[x for x in (base/'native_reference_gate.py').read_text().splitlines() if x.startswith('VERSION=')])))
