import inspect,sys
from check_physical_stack import run
from literal_two_placements import StackCubeTwoPlacements
code=StackCubeTwoPlacements.reward
src,first=inspect.getsourcelines(code);line=first+next(i for i,s in enumerate(src) if 'lower_done = u._released_lower.observe' in s)
state=None
def trace(f,e,a):
    global state
    if f.f_code is code.__code__ and e=='line' and f.f_lineno==line:
        d=f.f_locals;t=int(d['clock'][0])
        if 220<=t<287:
            flags=tuple(k for k in ('upper','held','carry','clean','base_ok','above','arrived','opening','release_window','over','release','flight','opened','seated','clear','touching_source','other_gripper','collision') if d[k].item())
            if state!=flags:
                print(t,round(float(d['xy'][0])*1000,1),round(float(d['z'][0])*1000,1),flags);state=flags
    return trace
sys.settrace(trace)
run()

