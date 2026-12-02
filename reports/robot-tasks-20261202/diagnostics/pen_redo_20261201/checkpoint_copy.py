from pathlib import Path
import subprocess,json,hashlib,sys
d=Path(__file__).resolve().parent
for rev in sys.argv[1:]:
    assert rev in ('r1','r2','r3')
    j='pen_redo_grasp_20261201_'+rev
    ssh=['D:/Program Files/Git/usr/bin/ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-p','2222','py@166.111.86.36']
    remote='/data4/py/'+j+'/artifacts/'
    history=json.loads(subprocess.check_output(ssh+['cat '+remote+'PROGRESS.json']))
    assert subprocess.run(ssh+['test -f '+remote+'COMPLETED.json || test -f '+remote+'FAILURE.json']).returncode==0
    expected=subprocess.check_output(ssh+['sha256sum '+remote+'latest.pt']).decode().split()[0]
    f=d/j/('checkpoint_'+str(history['steps'])+'.pt');temp=d/'tmp'/(j+'.partial')
    f.parent.mkdir(exist_ok=True)
    if not f.is_file():
        with temp.open('wb') as dest:subprocess.run(ssh+['cat '+remote+'latest.pt'],stdout=dest,check=True)
        assert hashlib.sha256(temp.read_bytes()).hexdigest()==expected
        temp.replace(f)
    assert hashlib.sha256(f.read_bytes()).hexdigest()==expected
    (f.parent/'checkpoint.json').write_text(json.dumps(dict(file=f.name,steps=history['steps'],sha256=expected,updates=history['updates']),indent=2))
    print(f.name,expected)
