import base64,json,zlib,hashlib
from pathlib import Path
d=Path(__file__).parent
def load(n):
    obj=json.loads((d/(n+'.result.json')).read_bytes())['data']
    files={k:base64.b64decode(v) for k,v in json.loads(zlib.decompress(base64.b64decode(obj['bundle']))).items()}
    return obj['spec'],obj['row'],files
if __name__=='__main__':
    s1,r1,a=load('source_for_port');s2,r2,b=load('inspect22_payload')
    print('files different', [k for k in a if k in b and a[k]!=b[k]])
    print('new files',sorted(a.keys()-b.keys()))
    print('spec diff',[(k,str(s1[k])[:92],str(s2.get(k))[:92]) for k in s1 if s1[k]!=s2.get(k) and k not in ('source_sha256','payload_pins','policy_source','queue_environment','native_environment')])
    print('row diff', [k for k in r1 if r1[k]!=r2.get(k)])
    for k in ('site_entry.py','long_entry.py','long_guard.py','native_phase_preflight.py'):
        if k in a:print(k,[l[:245] for l in a[k].decode().splitlines() if '/data4' in l or 'spec[' in l][:18])
    for k in a:
        if k.endswith('.pt'):print('pt',k)
    print('non-source files',{k for k in s1['payload_pins'] if k not in a})
    print('suites',[(k,s1['queue_environment'].get(k),s2['queue_environment'].get(k)) for k in s1['queue_environment'] if s1['queue_environment'].get(k)!=s2['queue_environment'].get(k) and k not in ['PYTHONPATH']][:30])
