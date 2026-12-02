from pathlib import Path
import json,os,time,sys,hashlib
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue')
jid='pa_cp2262_recipe_closed20_scratch50m_7009_20261129_r2'
read=lambda p:json.loads(p.read_bytes())
rows=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()))
j=next(x for x in rows if x['id']==jid);w=Path(j['workdir']);a=w/'artifacts'
import shutil,subprocess,ast
new=w.parent/'pa_closed20_batched_ledger_7009_20261130_r1'
new.mkdir();(new/'artifacts').mkdir();(new/'tmp').mkdir();(new/'runtime').symlink_to(w/'runtime',target_is_directory=True)
for p in w.glob('*.py'):shutil.copy2(p,new/p.name)
shutil.copy2(w/'CONTRACT.json',new/'CONTRACT.json')
s=(w/'train.py').read_text()
start=s.index(' def __init__(self):self.path=ROOT');end=s.index(' def before(self,kind,n):',start)
s=s[:start]+''' def __init__(self):
  self.path=ROOT/'BUDGET.json'
  self.state=json.loads(self.path.read_text())
  self.pending=0
 def read(self):
  return self.state.copy()
 def flush(self):
  atomic_json(self.path,self.state)
  self.pending=0
 def write(self,d):
  self.state=d
  self.state['updated']=time.time()
  self.pending+=1
  if self.pending>=32:self.flush()
'''+s[end:]
s=s.replace("  health=dict(iteration=iteration,", "  budget.flush()\n  health=dict(iteration=iteration,")
s=s.replace("  data=dict(iteration=iteration,training_completed=", "  budget.flush()\n  data=dict(iteration=iteration,training_completed=")
s=s.replace("   stats=summarize_attempts(cases)", "   budget.flush()\n   stats=summarize_attempts(cases)")
s=s.replace(" for iteration in range(1,c['iterations']+1):",''' resume=real_torch_load(ROOT/'source.pt',map_location='cpu',weights_only=False)
 assert resume['from_scratch'] and resume['initial_model_digest']==initial_digest
 assert resume['training_completed']==budget.read()['training_completed']==resume['iteration']*5120
 assert resume['budget']==budget.read()
 agent.load_state_dict(resume['model'])
 assert model_digest(agent.state_dict())==resume['model_digest']
 for opt,key in [(optimizer,'main_optimizer'),(roi_optimizer,'roi_optimizer'),(critic_optimizer,'critic_optimizer')]:
  opt.load_state_dict(resume[key])
  assert len(opt.state)==len(resume[key]['state'])
  states=list(opt.state_dict()['state'].values())
  for actual,expected in zip(states,resume[key]['state'].values()):
   assert actual.keys()==expected.keys()
   for k,v in actual.items():
    assert torch.equal(v.detach().cpu(),expected[k].detach().cpu()) if torch.is_tensor(v) else v==expected[k]
 restore_rng(resume['rng'],torch,np,random)
 scenes=resume['iteration']*n
 best=tuple(json.loads((W/'BEST.json').read_text())['rank'])
 save('RESUMED.json',dict(iteration=resume['iteration'],model_digest=resume['model_digest'],optimizer_states=[len(o.state) for o in (optimizer,roi_optimizer,critic_optimizer)],training_completed=resume['training_completed'],random_states_restored=True))
 first_iteration=resume['iteration']+1
 del resume
 for iteration in range(first_iteration,c['iterations']+1):''')
assert "for iteration in range(first_iteration," in s
compile(s,'train.py','exec');(new/'train.py').write_text(s)
# Check batched counters against the original implementation across train, eval and optimization events.
import tempfile
sys.path.insert(0,str(w));from support import atomic_json
def create_test(src,path):
 mod=next(x for x in ast.parse(src).body if isinstance(x,ast.ClassDef) and x.name=='Ledger');ns=dict(ROOT=path,json=json,time=time,atomic_json=atomic_json)
 exec(compile(ast.Module(body=[mod],type_ignores=[]),'ledger','exec'),ns);return ns['Ledger']()
with tempfile.TemporaryDirectory(dir='/dev/shm') as td:
 root=Path(td);ls=[]
 for name,code in [('old',(w/'train.py').read_text()),('new',s)]:
  p=root/name;p.mkdir();(p/'BUDGET.json').write_bytes((w/'BUDGET.json').read_bytes() if not ls else (root/'old/BUDGET.json').read_bytes());ls.append(create_test(code,p))
 for i in range(65):
  for l in ls:
   kind='train' if i%4 else 'evaluation';l.before(kind,16);l.after(kind,16)
   role=['roi','main','critic'][i%3];l.before_update(role)
   if i%3:l.after_update(role)
  assert {k:v for k,v in ls[0].read().items() if k!='updated'}=={k:v for k,v in ls[1].read().items() if k!='updated'}
 ls[1].flush();assert ls[1].read()==read(root/'new/BUDGET.json')
print('tested',new.name)

