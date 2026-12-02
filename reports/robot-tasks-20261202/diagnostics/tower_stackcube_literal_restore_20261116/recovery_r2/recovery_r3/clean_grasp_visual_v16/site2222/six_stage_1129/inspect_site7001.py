from pathlib import Path
import hashlib,json,sys,shutil
q=Path('/myhome/lpy/claude_exp_7001/claude_queue');sys.path.insert(0,str(q))
import unified_dispatcher as dispatcher
rows=[json.loads(x) for x in (q/'queue.jsonl').read_bytes().splitlines()]
own=[r for r in rows if 'tower' in r['id'] and r['id'].startswith('ours_tower_')]
homes=[]
for row in own[-14:]:
    work=Path(row['workdir'])
    homes.append([row['id'],row['status'],str(work), (work/'LONG_SPEC.json').is_file(),row.get('exit_code'),str(row.get('reason',''))[:120]])
parent=next((Path(r['workdir']) for r in reversed(own) if (Path(r['workdir'])/'LONG_SPEC.json').is_file()),None)
out=dict(rows=homes,storage=dispatcher.storage_ok() if hasattr(dispatcher,'storage_ok') else None,free=shutil.disk_usage('/myhome/lpy/claude_exp_7001').free,
         dispatcher=hashlib.sha256((q/'unified_dispatcher.py').read_bytes()).hexdigest())
if parent:
 s=json.loads((parent/'LONG_SPEC.json').read_bytes());r=json.loads((parent/'row.json').read_bytes())
 out.update(parent=str(parent),spec={k:s.get(k) for k in ('queue','workdir','dispatcher_sha256','fixture','allowed_gpu_uuids','readonly_links','queue_environment','max_runtime_seconds','native_environment','learning_source_sha256','source_sha256','resource_reference','physx_shared_library')},
 site=(parent/'site_entry.py').read_text()[:3200],row={k:r.get(k) for k in ('host','command','measured_peak_mib','peak_mib','allowed_gpus','kind')})
print(json.dumps(out))

