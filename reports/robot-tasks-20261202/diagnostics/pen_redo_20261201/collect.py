from pathlib import Path
import json, sys, subprocess, hashlib
d=Path(__file__).resolve().parent
ssh=['D:/Program Files/Git/usr/bin/ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-p','2222','py@166.111.86.36']
jobs={'audit':'eval_pen_redo_audit_2222_20261201_r1','learn':'pen_redo_grasp_20261201_'+(sys.argv[1] if len(sys.argv)>1 else 'r1'),'reward':'eval_pen_redo_reward_2222_20261201_r1'}
jobs['weights']='eval_pen_redo_weights_2222_20261201_r1'
jobs['support']='eval_pen_redo_support_2222_20261201_r1'
for role,j in jobs.items():
    if len(sys.argv)>2 and role not in sys.argv[2:]:
        continue
    remote='/data4/py/'+j+'/artifacts/'
    dest=d/(j if role=='learn' else role)
    dest.mkdir(exist_ok=True)
    ls=subprocess.run(ssh+['ls -1 '+remote],capture_output=True)
    for name in ls.stdout.decode().splitlines():
        if not (name.endswith('.npz') or name in ('INIT.json','history.jsonl','by_start.jsonl','kl_by_action.jsonl','PROGRESS.json','COMPLETED.json','FIRST_KL.json','FAILURE.json','NATIVE_MECHANICS_GUARD.json','NEUTRAL.json','SHARDS.json','NATIVE_REPORT.json','RESUMED.json','DONE.json','receipt.json','CONFIG.json','SUPPORT.json')):
            continue
        destfile=dest/name
        if name.endswith('.npz') and destfile.exists():continue
        tmp=d/'tmp'/('download_'+name)
        with tmp.open('wb') as out:
            subprocess.run(ssh+['cat '+remote+name],stdout=out,check=True)
        if name.endswith('.npz'):
            h=subprocess.check_output(ssh+['sha256sum '+remote+name]).decode().split()[0]
            assert hashlib.sha256(tmp.read_bytes()).hexdigest()==h
            import zipfile
            with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
            print(role,name,h,flush=True)
        tmp.replace(destfile)
