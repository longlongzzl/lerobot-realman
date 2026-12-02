from pathlib import Path
import json
from full_budget import Budget as BaseBudget
C=json.loads((Path(__file__).parent/'LONG_SPEC.json').read_text())
BATCH=12288;END=C['scratch_rollouts'];PRIOR_CHARGED=C['historical_charged'];CAP=C['new_training_cap']
TRAIN_CONTROLS=END*BATCH;EVAL_SETS=END//82+1;EVAL_CONTROLS=EVAL_SETS*8*32*300
DR_RESETS=sum((i-1)%5==0 for i in range(1,END+1))
LIMITS={'train':dict(lane_controls=TRAIN_CONTROLS,scene_steps=TRAIN_CONTROLS//128*5+600*(END*96+DR_RESETS+2),reset_once=25*(END*96+DR_RESETS+2),reconfigurations=DR_RESETS+1),'eval':dict(lane_controls=EVAL_CONTROLS,scene_steps=EVAL_CONTROLS//32*5+600*(EVAL_SETS*8+2),reset_once=25*(EVAL_SETS*8+2),reconfigurations=EVAL_SETS*8+2)}
assert PRIOR_CHARGED+TRAIN_CONTROLS==CAP and END==2441
class Budget(BaseBudget):
 def __init__(self,emit):
  super().__init__(emit,measurement=False);self.limits=LIMITS;self.max_updates=END*256;self.count={p:{k:0 for k in d}for p,d in LIMITS.items()};self.returned={p:{k:0 for k in d}for p,d in LIMITS.items()};self.last_iteration=0;self.charged_training=PRIOR_CHARGED
 def begin_rollout(self,it):
  if it!=self.last_iteration+1 or not 1<=it<=END:raise ValueError('fresh model nonsequential rollout')
  self.last_iteration=it;self.charged_training=PRIOR_CHARGED+it*BATCH
  if self.charged_training>CAP:raise ValueError('lifetime cap before control')
  self.emit('rollout_attempts.jsonl',dict(iteration=it,model_step_target=it*BATCH,attempted_training_steps=self.charged_training,new_scratch_charged_steps=it*BATCH,historical_charged=PRIOR_CHARGED,parent_checkpoint=None,refund=False,rollout_controls=BATCH),append=True)
 def snapshot(self):
  d=super().snapshot();d.update(model_step=self.returned['train']['lane_controls'],fresh_model_Adam=self.opt_return,lifetime_completed_Adam=C['historical_completed_Adam']+self.opt_return,historical_charged_training_controls=PRIOR_CHARGED,new_scratch_charged_training_controls=self.charged_training-PRIOR_CHARGED,original_training_cap=CAP,parent_checkpoint=None);return d
