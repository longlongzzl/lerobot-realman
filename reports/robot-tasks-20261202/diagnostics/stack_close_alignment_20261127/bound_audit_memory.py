"""Correct the queued replay memory estimate using the previous matching replay."""
import fcntl
import json
from pathlib import Path

q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
identity='eval_stack_close_alignment_22_20261127_r1'
old='eval_stack_fresh_gripper_22_20261125_r1'
with (q/'queue.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    table=q/'queue.jsonl'
    rows=[json.loads(l) for l in table.read_text().splitlines() if l.strip()]
    target=next(r for r in rows if r['id']==identity)
    previous=next(r for r in rows if r['id']==old)
    receipt=json.loads((q/(old+'.result.json')).read_text())
    assert receipt['status']=='completed' and receipt['observed_peak_mib']==7439
    assert target['evaluation_episodes']==previous['evaluation_episodes']==128
    assert target['command'][0]==previous['command'][0]
    assert target['status']=='queued' and not (q/(identity+'.launch.json')).exists()
    assert target['measured_peak_mib']==11000
    target['measured_peak_mib']=8000
    target['measured_reference_scope']='Same Stack 32-lane frozen actor and camera replay. Previous 128-episode audit peaked at 7439 MiB. Estimate 8000 MiB before dispatcher margin.'
    out=q/(identity+'.memory_update.tmp')
    out.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    out.replace(table)
print(json.dumps(dict(id=identity,status='queued',estimate_mib=8000,previous_peak_mib=7439)))
