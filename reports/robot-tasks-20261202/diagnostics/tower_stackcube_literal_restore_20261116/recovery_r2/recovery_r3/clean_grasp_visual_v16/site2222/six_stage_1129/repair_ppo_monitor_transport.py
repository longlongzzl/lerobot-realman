import ast,base64,json,zlib
from pathlib import Path
h=Path(__file__).resolve().parent
rpc=h.parent/'rpc_2222'
req=rpc/'requests'/'d5f9e7ed062246bc9e244a3638e911f8.json'
if req.exists():
    rec=json.loads(Path('D:/codex_project/机器人/diagnostics/stack_deploy_20261031/ready_ppo2222_2222.json').read_bytes())
    assert rec['rc']==0 and rec['data']['ready'] and rec['data']['cold']['model_step']==0
    assert Path(json.loads(req.read_bytes())['local_script']).name=='stage_ppo2222.py'
    req.rename(rpc/'cancelled_duplicates'/req.name)
for op in ['queue','read','verify','preserve','stage']:
    p=h/(op+'_ppo2222.py')
    t=p.read_text('utf8')
    if 'stdout=subprocess.PIPE' in t:continue
    t=t.replace('sys.exit(subprocess.run(','result=subprocess.run(').replace('))).returncode)', ')),stdout=subprocess.PIPE,stderr=subprocess.PIPE)\nprint(result.stdout.decode(),end="")\nprint(result.stderr.decode(),file=sys.stderr,end="")\nraise SystemExit(result.returncode)')
    compile(t,str(p),'exec')
    p.write_text(t,'utf8')
print('verified staging receipt and framed subprocess outputs')
