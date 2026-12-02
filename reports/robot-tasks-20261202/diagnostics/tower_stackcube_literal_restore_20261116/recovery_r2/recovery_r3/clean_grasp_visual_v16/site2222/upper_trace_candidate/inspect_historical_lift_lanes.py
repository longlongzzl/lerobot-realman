import hashlib,json
from pathlib import Path

root=Path('/myhome/lpy/claude_exp_queue_20261027/ours_tower_jaw_history_s1_7009_20261123')
n=root/'artifacts/native'
out={}
for it in [1230,1968]:
    ev=json.loads((n/('evaluation_%04d.json'%it)).read_bytes())
    lanes=[]
    for scene in ev['scenes']:
        q=scene['physical_quality']
        for i,(lo,li) in enumerate(zip(q['placement10_flags'],q['stable_lift4cm10_flags'])):
            if lo[0] and li[1]:
                lanes.append(dict(seed=scene['seed'],lane=i,fields=list(scene),metric_fields=list(q),
                                  retained=q['placement_end_flags'][i],last_held=q['end_held4cm_flags'][i],
                                  details={k:v[i] for k,v in q.items() if isinstance(v,list) and len(v)==32}))
    cp=n/('milestone_%04d.pt'%it)
    out[str(it)]=dict(lanes=lanes,checkpoint=cp.is_file(),checkpoint_sha=hashlib.sha256(cp.read_bytes()).hexdigest() if cp.is_file() else None,
                      model=ev['model_digest'],official_sha=hashlib.sha256((n/('evaluation_%04d.json'%it)).read_bytes()).hexdigest(),
                      camera=[p.name for p in (n/'camera').glob('*%04d*'%it)])
out['native']=[p.name for p in n.iterdir() if p.is_dir()]
out['task']=[p.name for p in root.iterdir() if p.name.endswith('.json')]
print(json.dumps(out))
