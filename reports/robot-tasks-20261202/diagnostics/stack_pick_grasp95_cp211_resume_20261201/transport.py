import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

here = Path(__file__).resolve().parent
project = here.parents[1]
sys.path.insert(0, str(project/'diagnostics/stack_abs_retry_home_20261111/reward_lift_v1'))
from transfer_lift_video import run

scratch = project/'tmp/stack_abs_retry_home_20261111'
bundle = scratch/'stack_cp211_22_source.tar'
operation = sys.argv[1]
try:
    if operation == 'export':
        script = here/'export_cp211_remote.py'
        incomplete = bundle.with_suffix('.partial')
        with incomplete.open('wb') as stream:
            run('22','PYTHONDONTWRITEBYTECODE=1 python3 -B -', script, input=script.read_bytes(), stdout=stream)
        incomplete.replace(bundle)
        print(bundle.stat().st_size)
    elif operation == 'stage':
        script = here/'stage_resume_zz.py'
        header = ('ADAPTER='+repr((here/'adapt_resume_source.py').read_bytes())+'\n'
                  +'RESUME_STATE='+repr((here/'resume_state.py').read_bytes())+'\n').encode()+script.read_bytes()
        compile(header, str(script), 'exec')
        upload = scratch/'stack_cp211_resume_zz.bin'
        with upload.open('wb') as out, bundle.open('rb') as archive:
            out.write(len(header).to_bytes(8, 'big'))
            out.write(header)
            shutil.copyfileobj(archive, out)
        bootstrap = "import sys; b=sys.stdin.buffer; n=int.from_bytes(b.read(8),'big'); exec(compile(b.read(n),'<Stack CP211 stage>','exec'))"
        python = '/data-training/zz/claude_robot_rl/envs/maniskill3/bin/python'
        with upload.open('rb') as stream:
            result = run('zz', 'PYTHONDONTWRITEBYTECODE=1 '+python+' -B -c '+shlex.quote(bootstrap),
                         script, stdin=stream, stdout=subprocess.PIPE)
        report = json.loads(result.stdout)
        (here/'REGISTERED.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        print(json.dumps(report))
    else:
        script = here/(operation+'.py')
        result = run('zz','PYTHONDONTWRITEBYTECODE=1 python3 -B -',script,
                     input=script.read_bytes(),stdout=subprocess.PIPE)
        print(result.stdout.decode('utf-8'), end='')
        if operation == 'watch_resume':
            report = json.loads(result.stdout)
            (here/'STATUS.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
except subprocess.CalledProcessError as exc:
    raise SystemExit(exc.stderr.decode('utf-8','replace')) from None

