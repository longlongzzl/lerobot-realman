from pathlib import Path
import sys,fcntl,json,shutil
q=next(p for p in (Path('/myhome/lpy/claude_exp_7001/claude_queue'),Path('/home/lpy/claude_exp_queue_20261027/claude_queue')) if (p/'unified_dispatcher.py').is_file())
sys.path.insert(0,str(q));import unified_dispatcher as d
with (q/'dispatcher.lock').open('a') as lk:
    try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB);locked=False
    except BlockingIOError:locked=True
rows=[r for r in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if r['status'] in ('running','starting','queued')]
print(json.dumps(dict(host=d.C['host'],queue=str(q),locked=locked,free_gib=shutil.disk_usage(q).free/2**30,storage_ok=d.storage_ok(),active=[(r['id'],r['status']) for r in rows][:9],gpus=d.C.get('allowed_gpus'))))
