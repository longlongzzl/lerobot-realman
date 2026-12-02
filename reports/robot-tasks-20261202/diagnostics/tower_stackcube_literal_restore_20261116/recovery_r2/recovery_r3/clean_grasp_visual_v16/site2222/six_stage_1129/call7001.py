import sys,json
from pathlib import Path
here=Path(__file__).resolve().parent
ops=Path('D:/codex_project/机器人/diagnostics/stack_deploy_20261031')
sys.path.insert(0,str(ops))
from remote import run
f=sys.argv[1]
ans=run('7001',here/(f+'.py'))
(here/(f+'.result.json')).write_text(json.dumps(ans,ensure_ascii=False,indent=2),'utf8')
if ans['rc']:raise SystemExit(ans.get('stderr','')[-1700:])
print(json.dumps(ans.get('data',{}),ensure_ascii=False)[:2000])

