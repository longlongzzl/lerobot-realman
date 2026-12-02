from inspect_carry_train_pack import unpack
from pathlib import Path
import json,ast,zlib,base64,difflib
def get(name):
    t=ast.parse(unpack(name))
    fields={n.targets[0].id:ast.literal_eval(n.value) for n in t.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None) in ('BLOB','SPEC','ROW')}
    files={k:base64.b64decode(v) for k,v in json.loads(zlib.decompress(base64.b64decode(fields['BLOB']))).items()}
    return fields,files
if __name__=='__main__':
    seven,f=get('stage_ppo7001');two,g=get('stage_ppo2222')
    for n in ['action_domain_training_bridge.py','full_task_factory.py','native_reference_gate.py','full_task_contract.py','reference/tower_ppo_training.py','six_stage_training.py','verify_ppo_numerics.py']:
        print(n, '\n'.join([l[:180] for l in difflib.unified_diff(f[n].decode().splitlines(),g[n].decode().splitlines(),n=0)][:18]))
    s=seven['SPEC'];r=seven['ROW']
    print({k:r.get(k) for k in ['allowed_gpus','status','hold_reason','priority','command','measured_peak_mib','required_gib','external_metadata_directories']})
    print(s['external_metadata_directories'])

