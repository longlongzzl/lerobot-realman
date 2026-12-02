from pathlib import Path
import subprocess,base64,json,hashlib,zipfile,io
d=Path(__file__).resolve().parent
code="""
from pathlib import Path
import hashlib,zipfile,sys,json,io
p=Path('/data4/py/pen_redo_grasp_20261201_r3')
pins=json.loads((p/'SOURCE_MANIFEST.json').read_text())
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
    for source,h in pins.items():
        f=Path(source)
        if f.parent==p and f.suffix=='.py':
            b=f.read_bytes()
            assert hashlib.sha256(b).hexdigest()==h
            z.writestr(f.name,b)
    for n in ['ADMISSION.json','SOURCE_MANIFEST.json','artifacts/CONFIG.json']:
        z.writestr(n,(p/n).read_bytes())
sys.stdout.buffer.write(buf.getvalue())
"""
ssh=['D:/Program Files/Git/usr/bin/ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-p','2222','py@166.111.86.36']
b=subprocess.check_output(ssh+['python3 -'],input=code.encode())
with zipfile.ZipFile(io.BytesIO(b)) as z:
    assert z.testzip() is None
    pins=json.loads(z.read('SOURCE_MANIFEST.json'))
    for n in z.namelist():
        if n.endswith('.py'):assert hashlib.sha256(z.read(n)).hexdigest()==pins['/data4/py/pen_redo_grasp_20261201_r3/'+n]
p=d/'原生训练与奖励代码.zip'
p.write_bytes(b)
print(p.name,len(b))
