from pathlib import Path
R=Path('/home/lpy/claude_exp/pa_cp3062_policy_rgb_22_20261126_r1')
a=(R/'replay_worker.py').read_text().splitlines()
print(*(str(i+1)+' '+a[i] for i in list(range(84,99))+list(range(174,202))),sep='\n')
for n in ('pa_grasp_training.py','pa_grasp_attempts.py','support.py'):
    a=(R/n).read_text().splitlines()
    for i,l in enumerate(a):
        if l.startswith(('def grasp_frame','def summarize','def restore_rng','def capture_rng')):
            print(n, *a[i:i+28],sep='\n')
