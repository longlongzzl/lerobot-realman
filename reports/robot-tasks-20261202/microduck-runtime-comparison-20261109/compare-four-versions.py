import sys,json,math,types,importlib.util
from pathlib import Path
here=Path(__file__).resolve().parent
# Prevent the snapshot importing a real hardware transport.
for name in ('pwd','studio','studio.bus','studio.bus.xl330','studio.servo'):
 sys.modules[name]=types.ModuleType(name)
sys.modules['studio.bus.xl330'].BusError=RuntimeError
sys.modules['studio.bus.xl330'].Xl330Bus=None
sys.modules['studio.servo'].IDS=[20,21,22,23,24,30,31,32,33,34,10,11,12,13,14]
sys.modules['studio.servo'].NAMES={}
sys.modules['studio.servo'].load_directions=lambda _: {}
spec=importlib.util.spec_from_file_location('rd05_robotd',here/'rd05_robotd.snapshot.py')
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
from rd05_robotd import Controller,HOME,JOINTS,IDS,LOW,HIGH,RAD,np,observation
class TestBus:
 def __init__(self):self.data={}
 def sync_write(self,address,width,items):
  for i,b in items:self.data[i,address]=b
 def sync_read(self,ids,address,width):
  regs={80:(80,82,84),108:(108,112)}
  return {i:(0,b''.join(self.data[i,a] for a in regs[address])) for i in ids}

import onnxruntime as ort
from pathlib import Path
import itertools,hashlib
root=here/'pollen-microduck-v0.10.0'/'policies'
velstand=here/'velstand-v5.onnx'
velstand_v8=here.parent/'microduck-official-xl330-policies-20261106'/'downloads'/'velstand.onnx'
models={name:velstand if name=='velstand' else root/(name+'.onnx') for name in ('velstand','alpha_walking','alpha_stand')}
models['velstand_v8']=velstand_v8
sessions={}
for name in models:
 options=ort.SessionOptions()
 options.intra_op_num_threads=1;options.inter_op_num_threads=1
 sessions[name]=ort.InferenceSession(str(models[name]),options,providers=['CPUExecutionProvider'])
def action(model, obs):
 s=sessions[model]
 return s.run(None,{s.get_inputs()[0].name:obs.reshape(1,61)})[0].reshape(14)
alpha=np.array([.7]*5+[.5]*5+[.7]*5)
legs=np.array([0,1,2,3,4,10,11,12,13,14])
class Reference:
 def __init__(self, old, same_model, volts, vel_name='velstand'):
  self.old=old
  self.same_model=same_model
  self.volts=volts
  self.vel_name=vel_name
  self.previous=np.zeros(14)
  self.filtered=None
  self.twist=np.zeros(3)
 def tick(self,q,v,imu,cmd):
  self.twist+=.2*(cmd-self.twist)
  stand=self.old and not self.same_model and np.linalg.norm(self.twist)<=.05
  model=('alpha_stand' if stand else 'alpha_walking') if self.old and not self.same_model else self.vel_name
  self.previous=action(model,observation(imu,q,v,self.previous,self.twist))
  gain=(1. if stand else .9)*(1. if self.old else 7.4/max(6.,min(self.volts,9.5)))
  desired=HOME.copy()
  desired[JOINTS]+=gain*self.previous
  self.filtered=desired if self.filtered is None else alpha*desired+(1-alpha)*self.filtered
  return model,np.clip(self.filtered,-math.pi,math.pi)
result={}
for case,volts,dynamic in [('home_7.4v',7.4,False),('varying_7.4v',7.4,True),('varying_7.1v',7.1,True)]:
 c=Controller(TestBus(),directory=here,policy=velstand)
 assert c.zero is not None,c.configuration_error
 c.bounds=np.array([[0,4095]]*15);c.drive_modes=[0]*15;c.velocity_limits=[445]*15
 c.last_goal=HOME.copy();c.prepare_walk()
 refs={'fanduck_v010_defaults':Reference(True,False,volts),
       'v010_forced_velstand':Reference(True,True,volts),
       'pollen_v015':Reference(False,False,volts),
       'pollen_main':Reference(False,False,volts),
       'pollen_main_v8':Reference(False,False,volts,'velstand_v8')}
 rows=[]
 for frame in range(65):
  t=max(0,frame-15)*.02
  requested=np.array([.25 if frame>=15 else 0.,0.,0.])
  q=HOME.copy();v=np.zeros(15)
  pitch=0.;gyro_y=0.
  if dynamic and frame>=15:
   amps=np.deg2rad([0,2,9,12,8,0,0,0,0,0,0,-2,9,12,8])
   phase=np.array([0]*10+[math.pi]*5)
   q+=amps*(np.sin(2*math.pi*1.7*t+phase)-np.sin(phase))
   v=amps*2*math.pi*1.7*np.cos(2*math.pi*1.7*t+phase)
   pitch=.11*math.sin(2*math.pi*.9*t)
   gyro_y=.11*2*math.pi*.9*math.cos(2*math.pi*.9*t)
  imu={'gravity':[math.sin(pitch),0.,-math.cos(pitch)],'gyro':[0.,gyro_y,0.],'sample_monotonic':0.}
  c.frame=frame;c.q=q;c.velocity=v;c.imu=imu;c.twist=requested.copy()
  goal=c.walk_target();c.last_goal=goal
  targets={k:rt.tick(q,v,imu,requested) for k,rt in refs.items()}
  targets['rd05_python']=('velstand',goal)
  targets['rd05_without_slew_counterfactual']=('velstand',np.clip(np.clip(c.filtered,LOW,HIGH),c.walk_low,c.walk_high))
  for rt in refs.values():assert np.max(np.abs(c.walk_twist-rt.twist))<1e-12
  assert np.max(np.abs(c.previous-refs['pollen_v015'].previous))<1e-7
  rows.append({'frame':frame,'requested':requested.tolist(),'applied':c.walk_twist.tolist(),
    'net':{k:m for k,(m,_) in targets.items()},
    'targets_deg':{k:np.rad2deg(t).round(6).tolist() for k,(_,t) in targets.items()},
    'rd05_slew_ids':c.walk_trace[-1]['slew_ids'],'rd05_clipped_ids':c.walk_trace[-1]['clipped_ids']})
 sums={}
 for a,b in itertools.combinations(rows[0]['targets_deg'],2):
  errors=np.array([np.asarray(row['targets_deg'][a])[legs]-np.asarray(row['targets_deg'][b])[legs] for row in rows])
  sums[a+' / '+b]={'first_max':float(np.max(np.abs(errors[0]))),
     'stand_max':float(np.max(np.abs(errors[:15]))),'move_max':float(np.max(np.abs(errors[15:]))),
     'move_rms':float(np.sqrt(np.mean(errors[15:]**2)))}
 result[case]={'volts':volts,'pairwise':sums,'frames':rows}
print(json.dumps({'model_sha256':{name:hashlib.sha256(models[name].read_bytes()).hexdigest() for name in sessions},'results':result},separators=(',',':')))
