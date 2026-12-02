"""Finite NEW full-task budget; every native operation hard-capped before call.
No fsync per physics step. Whole rollout worst-case intents are durable up-front.
"""
import contextlib,json,time,math
TRAIN_ENVS=128;EVAL_ENVS=32;STEPS=96;BATCH=12288;ITERATIONS=4068
TRAIN_CONTROLS=49_987_584;EVAL_SETS=50;EVAL_CONTROLS=EVAL_SETS*8*32*300
MAX_UPDATES=ITERATIONS*32*8
# Each training vector control can cause one selective reset. Add all scheduled
# DR resets plus constructor/explicit initialization. Each full requested reset
# has <=5 outer x5 inner reset_once attempts; full settling <=500 Scene, and
# conservative <=4 clear/restore Scene per reset_once. These are mathematical
# worst-case bounds, not predicted actual use or granted quantities.
TRAIN_RESET_REQUESTS=ITERATIONS*STEPS+((ITERATIONS-1)//5+1)+2
EVAL_RESET_REQUESTS=EVAL_SETS*8+2
LIMITS={
 'train':dict(lane_controls=TRAIN_CONTROLS,scene_steps=TRAIN_CONTROLS//128*5+600*TRAIN_RESET_REQUESTS,reset_once=25*TRAIN_RESET_REQUESTS,reconfigurations=((ITERATIONS-1)//5+1)+1),
 'eval':dict(lane_controls=EVAL_CONTROLS,scene_steps=EVAL_CONTROLS//32*5+600*EVAL_RESET_REQUESTS,reset_once=25*EVAL_RESET_REQUESTS,reconfigurations=EVAL_SETS*8+1)}
TOTAL_SCENE=sum(x['scene_steps'] for x in LIMITS.values())
TOTAL_LANEPHYSICS=LIMITS['train']['scene_steps']*128+LIMITS['eval']['scene_steps']*32
class Budget:
 def __init__(self,emit,measurement=False):
  self.limits=LIMITS if not measurement else {'train':dict(lane_controls=12288,scene_steps=59880,reset_once=2475,reconfigurations=2),'eval':dict(lane_controls=76800,scene_steps=18000,reset_once=250,reconfigurations=9)}
  self.max_updates=256 if measurement else MAX_UPDATES
  self.emit=emit;self.current='train';self.count={p:{k:0 for k in x} for p,x in self.limits.items()};self.returned={p:{k:0 for k in x} for p,x in self.limits.items()};self.opt_attempt=0;self.opt_return=0;self.charged_training=0
 @contextlib.contextmanager
 def phase(self,name):
  old=self.current;self.current=name
  try:yield
  finally:self.current=old
 def before(self,key,amount=1):
  p=self.current
  if self.count[p][key]+amount>self.limits[p][key]:raise RuntimeError('physical budget closed before '+p+':'+key)
  self.count[p][key]+=amount
 def after(self,key,amount=1):self.returned[self.current][key]+=amount
 def before_control(self,n):self.before('lane_controls',n)
 def returned_control(self,n):self.after('lane_controls',n)
 def begin_rollout(self,it):
  if it<1 or it>ITERATIONS or self.charged_training!=(it-1)*BATCH:raise ValueError('nonsequential whole-rollout debit')
  self.charged_training=it*BATCH
  self.emit('rollout_attempts.jsonl',dict(iteration=it,attempted_training_steps=self.charged_training,rollout_controls=BATCH,uncertain_tail_refund=False,setup_worst_case_reservation=dict(reset_once=25*(STEPS+1),scene_steps=STEPS*5+600*(STEPS+1))),append=True)
 def optimizer_before(self):
  if self.opt_attempt>=self.max_updates:raise RuntimeError('optimizer budget before Adam')
  self.opt_attempt+=1
 def optimizer_after(self):self.opt_return+=1
 def snapshot(self):return dict(actual_attempts=self.count,actual_returned=self.returned,Adam_attempts=self.opt_attempt,Adam_returned=self.opt_return,charged_training_controls=self.charged_training,physical_limits=self.limits,total_scene_cap=sum(x['scene_steps'] for x in self.limits.values()),total_lanephysics_cap=self.limits['train']['scene_steps']*128+self.limits['eval']['scene_steps']*32)