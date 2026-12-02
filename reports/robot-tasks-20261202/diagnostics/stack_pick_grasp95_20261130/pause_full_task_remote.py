import hashlib,json,os,time
from pathlib import Path
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue')
name='stack_capture_aligned_resume_30m_7009_20261130_r1'
row=next(r for line in (q/'queue.jsonl').read_text().splitlines() if line.strip()
         for r in [json.loads(line)] if r['id']==name)
w=Path(row['workdir']);assert w==q.parent/name
guard=Path(row['env']['OURS_STOP_FILE']);assert guard==w/'stop_request.json'
if MODE=='request':
    assert row['status']=='running'
    lease=json.loads(Path(row['lease']).read_text())
    assert lease['status']=='running'
    marker=dict(owner='Stack',operation='pause_after_checkpoint',reason='User prioritizes Pick-style grasp to 95%',at=time.time())
    data=(json.dumps(marker)+'\n').encode()
    tmp=w/'stop_request.grasp95.pending'
    with tmp.open('xb') as f:f.write(data)
    try:
        os.link(str(tmp),str(guard))
    finally:
        tmp.unlink()
    print(json.dumps(dict(requested=True,checkpoint_pause=True,sha256=hashlib.sha256(data).hexdigest())))
else:
    def read(p):
        return json.loads(p.read_text()) if p.is_file() else None
    a=w/'artifacts'
    safe=read(w/'SAFE_PAUSED.json')
    receipt=read(q/(name+'.result.json'))
    cp=read(a/'resume.pt.json')
    stats=read(a/'BUDGET.json')
    complete=bool(safe and receipt and receipt.get('exit_code')==0)
    if complete:
        assert hashlib.sha256(guard.read_bytes()).hexdigest()==safe['stop_sha256']
        assert safe['checkpoint_sha256']==cp['sha256']==hashlib.sha256((a/'resume.pt').read_bytes()).hexdigest()
        assert cp['step']==stats['completed_model_steps']==stats['charged_model_steps']==safe['step']
        assert not read(a/'TRAINING_COMPLETE.json')
    print(json.dumps(dict(id=name,status=row['status'],pause_complete=complete,paused=safe,result=receipt,
                          checkpoint=cp,charged=stats['charged_model_steps'],
                          previous_cap=stats['authorized_model_step_cap'],
                          remaining=stats['authorized_model_step_cap']-stats['charged_model_steps'] if complete else None)))
