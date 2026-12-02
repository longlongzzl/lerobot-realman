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
    print('REMOTE_DOCK_NATIVE_DR_PASS', flush=True)
    guarded(['run_training_paper.py', 'train'], 'train.log')

    weights=list(Path('runs').glob('remote_dock_home_reach_s3_*/final_ckpt.pt'))
    assert len(weights)==1, weights
    with Path('final_eval.log').open('xb') as stream:
        subprocess.run([sys.executable,'-B','-u','evaluate_dock.py',str(weights[0]),'TRAIN_CONFIG.json','final_eval'],
                       stdout=stream,stderr=subprocess.STDOUT,check=True)
