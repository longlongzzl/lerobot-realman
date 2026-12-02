"""Select one already recorded HOME episode which lifted green, and preserve its synchronized geometry."""
from pathlib import Path
import base64
import hashlib
import json

art = Path('/data4/py/diag_tower_reference_release_roles_1640_2222_20261126/artifacts')
assert (art/'TEARDOWN_READY.json').is_file()
report = json.loads((art/'REPORT.json').read_bytes())
assert report['model'] == report['donor_model'] and report['train_steps'] == report['optimizer_updates'] == 0
candidates = []
for scene in report['scenes']:
    lane = scene['lane']
    case = scene['rows'][lane]
    if scene['mode'] == 'release_roles' and 0 < case['first']['base'] < case['first']['grip3'] <= case['first']['lift10']:
        candidates.append((scene, case))
scene, case = next(((s, r) for s, r in candidates if (s['seed'],s['lane'])==(675793,21)), candidates[0])
clip = (art/scene['clip']).read_bytes()
assert hashlib.sha256(clip).hexdigest() == scene['clip_sha'] and len(clip) < 4_000_000
print(json.dumps(dict(media=base64.b64encode(clip).decode(), sha=scene['clip_sha'], frames=(case['end']+3)//4,
                      seed=scene['seed'], lane=scene['lane'], step=1640*12288, model=report['model'], case=case)))
