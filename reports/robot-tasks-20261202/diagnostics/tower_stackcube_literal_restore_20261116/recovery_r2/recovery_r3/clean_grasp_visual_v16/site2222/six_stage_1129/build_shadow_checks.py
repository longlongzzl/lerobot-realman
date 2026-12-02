from pathlib import Path
import ast,base64,zlib
d=Path(__file__).resolve().parent
s=(d/'release_fall_probe22.py').read_text('utf8')
s=s.replace("p=subprocess.run([",'''import base64,zlib
candidate=zlib.decompress(base64.b64decode(CANDIDATE)).decode()
patch="import types,sys\\nm=types.ModuleType('literal_two_placements')\\nexec("+repr(candidate)+",m.__dict__)\\nsys.modules[m.__name__]=m\\n"
reg=patch+(w/'verify_six_stage.py').read_text()
def run(src):
    p=subprocess.run([''')
s=s[:s.index("if p.returncode:")]+"""    if p.returncode:raise RuntimeError(p.stderr.decode()[-1300:])
    return json.loads(p.stdout.decode().splitlines()[-1])
base=run(src)
fixed=run(patch+src)
assert base['handoff']==[True,True,True,False,False] and all(fixed['handoff']) and not any(fixed['collision'])
negative=src.replace('[.010,.015,.020,.030,.050]','[.040,.040,.040,.075,.040]').replace('    step()\\n    assert u._stack_pairs.over_goal.all()', '    red.pose.p[0,0]+=.025\\n    step()')
negative=negative.replace('        forces(red,blue)[:,2]=(gap<=0).float()', '''        touches[2,1]=(i==1)
        jaw[1,7]=.55 if i<=3 else 0.
        forces(red,blue)[:,2]=(gap<=0).float()''')
denied=run(patch+negative)
assert denied['handoff']==[False,False,False,False,True],denied
result=run(reg)
assert result['passed']
print(json.dumps(dict(original=base,candidate=fixed,negative=denied,regression=result)))
"""
candidate=base64.b64encode(zlib.compress((d/'centered_flight_candidate.py').read_bytes()))
s='CANDIDATE='+repr(candidate)+'\n'+s
compile(s,'shadow_cpu','exec')
(d/'shadow_cpu22.py').write_text(s,'utf8')

