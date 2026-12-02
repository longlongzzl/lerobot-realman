from pathlib import Path
import json,os,time,sys
h=Path(__file__).resolve().parent
sys.path.insert(0,str(h.parent))
from zz_run import run
output=Path('D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129/空中松爪验证.json')
while True:
    res=run('zz',h/'check_paired_flight.py')
    (h/'check_paired_flight.result.json').write_text(json.dumps(res,ensure_ascii=False),'utf8')
    if res['rc']:
        print(res.get('stderr','')[-1000:],flush=True)
    else:
        info=res['data']
        if info['status']=='completed':
            assert info['passed']
            cpu=json.loads((h/'shadow_cpu22.result.json').read_bytes())['data']
            geom=json.loads((h/'overlap_baseline_fixed.result.json').read_bytes())['data']
            temp=output.with_suffix('.pending')
            temp.write_text(json.dumps(dict(cpu=cpu,same_physical_steps=info,previous_policy_geometry_on_22=geom),ensure_ascii=False,indent=2),'utf8')
            os.replace(temp,output);break
        if info['status'] in ('held','failed','cancelled','stopped'):
            raise RuntimeError(info)
    time.sleep(60)

