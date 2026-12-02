from check_recorded_transitions import replay
from pathlib import Path
import inspect,sys
import literal_two_placements as reward
source,first=inspect.getsourcelines(reward.StackCubeTwoPlacements.reward)
line=first+next(i for i,x in enumerate(source) if 'lower_done = u.' in x)
root=Path('D:/codex_project/机器人/tmp/tower_pad_trace_20261201')
seed,lane,start,stop=map(int,sys.argv[1:5])
def capture(f,e,a):
    if f.f_code is reward.StackCubeTwoPlacements.reward.__code__ and e=='line' and f.f_lineno==line:
        l=f.f_locals;t=int(l['clock'][lane])-1
        if start<=t<=stop:
            keys=['held','touching_source','carry','clean','opening','above','release_window','airborne','arrived','over','release','clear','bad_support','other_gripper','arm_hit','table']
            print(t,' '.join(k for k in keys if l[k][lane]),'zgap',round(float(l['air_gap'][lane])*1000,1),'xy',round(float(l['xy'][lane])*1000,1))
    return capture
import torch
torch.set_num_threads(2)
sys.settrace(capture)
replay(root/f'jaw_{seed}.npz')

