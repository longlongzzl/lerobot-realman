"""Drive the measured grasp targets with real finger/box collision bodies."""
import json
from check_physical_stack import run

if __name__ == '__main__':
    cases=[]
    for offsets in ((0.,0.),(.006,-.006),(-.006,.006)):
        r=run(offsets)
        assert r['sequence']==[1,2,3,4,5,6] and r['handed_off'] and r['full_stable20']
        assert r['collision_ticks']==0
        for landing in r['landings']:
            if landing['pick_offset_mm']:
                assert landing['pick_offset_mm']*landing['target_pad_offset_xy_mm'][1]>0
        cases.append(r)
    print(json.dumps(dict(passed=True,cases=cases)))

