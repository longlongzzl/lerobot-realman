import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile

here=Path(__file__).resolve().parent
scratch=here.parents[1]/'tmp/stack_abs_retry_home_20261111'
sys.path.insert(0,str(here.parent/'stack_abs_retry_home_20261111/reward_lift_v1'))
from transfer_lift_video import run

export=here/'export_unstarted_audit.py'
stage=here/'stage_audit_2222.py'
package=scratch/'stack_close_alignment_replay_2222.tar'
try:
    with package.open('wb') as raw:
        run('22','PYTHONDONTWRITEBYTECODE=1 python3 -B -',export,input=export.read_bytes(),stdout=raw)
    with tarfile.open(package) as verified:
        assert len(json.load(verified.extractfile('REPLAY_MANIFEST.json')))==len(verified.getmembers())-1
    bootstrap="import sys; b=sys.stdin.buffer; n=int.from_bytes(b.read(8),'big'); exec(compile(b.read(n),'<audit stage>','exec'))"
    with (scratch/'stack_close_alignment_replay_2222.bin').open('w+b') as payload,package.open('rb') as raw:
        code=stage.read_bytes()
        payload.write(len(code).to_bytes(8,'big'))
        payload.write(code)
        shutil.copyfileobj(raw,payload)
        payload.seek(0)
        out=run('2222','PYTHONDONTWRITEBYTECODE=1 /data4/py/baseline_validation_22/venv/bin/python -B -c '+shlex.quote(bootstrap),
                stage,stdin=payload,stdout=subprocess.PIPE)
except subprocess.CalledProcessError as e:
    raise RuntimeError(e.stderr.decode(errors='replace')) from None
result=json.loads(out.stdout)
(here/'AUDIT_2222_REGISTERED.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result))
