"""Run the native visual gate and launch the learner only after it passes."""
import json
from pathlib import Path
import subprocess
import sys


def guarded(command, filename):
    if Path('site_runtime_entry.py').is_file():
        command = ['site_runtime_entry.py', *command]
    with Path(filename).open('xb') as stream:
        process = subprocess.run([sys.executable, '-B', '-u', *command], stdout=stream, stderr=subprocess.STDOUT)
    if process.returncode:
        tail = Path(filename).read_text(errors='replace')[-5000:]
        print(tail, file=sys.stderr, flush=True)
        raise RuntimeError(f'{command[-1]} returned {process.returncode}')


if __name__ == '__main__':
    assert Path.cwd() == Path(__file__).resolve().parent
    guarded(['run_paper.py', 'audit'], 'audit.log')
    report = json.loads(Path('NATIVE_DR.json').read_text())
    assert report['passed'] and len(report['rebuilds']) == 8
    print('CUP_NESTING_NATIVE_DR_PASS', flush=True)
    guarded(['run_training_paper.py', 'train'], 'train.log')
