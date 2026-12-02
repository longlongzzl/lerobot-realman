from pathlib import Path
import json,os,time,sys,hashlib
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue')
jid='pa_cp2262_recipe_closed20_scratch50m_7009_20261129_r2'
read=lambda p:json.loads(p.read_bytes())
rows=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()))
j=next(x for x in rows if x['id']==jid);w=Path(j['workdir']);a=w/'artifacts'
new=w.parent/'pa_closed20_batched_ledger_7009_20261130_r1'
s=(new/'switch.py').read_text()
assert read(new/'SWITCH.json')['stage']=='failed' and (new/'source.pt').exists() and not (new/'artifacts/ONCE.json').exists()
i=s.index(" src=a/'latest.pt'");k=s.index(" old=read(w/'BUDGET.json')",i)
s=s[:i]+s[k:];s=s.replace('text=True','universal_newlines=True')
exec(compile(s,'finish_after_checkpoint','exec'))
print((new/'SWITCH.json').read_text())

