from pathlib import Path
import fcntl
import hashlib
import json
import sys
import tarfile

queue=Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
id='eval_stack_close_alignment_22_20261127_r1'
table=queue/'queue.jsonl'
with (queue/'queue.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    rows=[json.loads(line) for line in table.read_text().splitlines() if line]
    row=next(x for x in rows if x['id']==id)
    assert row['status']=='queued' and not (queue/(id+'.launch.json')).exists()
    work=Path(row['workdir'])
    assert not (work/'artifacts/audit.log').exists()
    manifest=row['transfer_manifest']
    assert manifest and len(manifest)>15
    for name,expected in manifest.items():
        assert hashlib.sha256((work/name).read_bytes()).hexdigest()==expected,name
    row.update(status='held',future_dispatch_disabled=True,hold_reason='Unstarted paired Stack replay moved to 2222 for GPU capacity')
    pending=queue/(id+'.move.tmp')
    pending.write_text(''.join(json.dumps(x)+'\n' for x in rows))
    pending.replace(table)
    (work/'TRANSFER_HOLD.json').write_text(json.dumps(dict(id=id,confirmed_unstarted=True,target='2222')))
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as bundle:
    import io
    data=json.dumps(manifest).encode()
    m=tarfile.TarInfo('REPLAY_MANIFEST.json')
    m.size=len(data)
    bundle.addfile(m,io.BytesIO(data))
    for name in manifest:
        bundle.add(work/name,arcname=name,recursive=False)
