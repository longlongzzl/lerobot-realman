from pathlib import Path
import json
w=Path('/home/lpy/claude_exp/pa_closed20_mixed_video_20261130_r1');v=w/'runtime/pick_anything_v11_contact_approach_20261018'
print(json.dumps({str(p.relative_to(w)): [l.strip() for l in p.read_text().splitlines() if any(s in l for s in ['VISDEX_URDF_ROOT','ASSET_ROOT =','sys.path','runtime','source_root'])][:30] for p in [v/'parent_v52.py',w/'train.py',w/'runtime/runtime_audit.py',w/'runtime/asset_cache.py']}))
