from pathlib import Path
import base64
import hashlib
import json
import cv2

here = Path(__file__).resolve().parent
read = lambda name: json.loads((here/name).read_bytes())['data']
video = read('export_reference_transport.result.json')
trace = read('score_reference_transport.result.json')['diag_tower_reference_release_roles_1640_2222_20261126']
case = next(r for r in trace if (r['seed'],r['lane']) == (video['seed'],video['lane']))
assert case['stable_lift10']
movie = base64.b64decode(video['media'], validate=True)
assert hashlib.sha256(movie).hexdigest() == video['sha']
path = here/('Tower_StackCube_HOME_ref095_frozen_%d_%d_lane%02d.mp4' % (video['step'],video['seed'],video['lane']))
path.write_bytes(movie)
cap = cv2.VideoCapture(str(path))
count = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    assert frame.shape == (128,128,3)
    count += 1
cap.release()
assert count == video['frames'] > 0
print(json.dumps(dict(file=str(path), frames=count, first=video['case']['first'], geometry=case), ensure_ascii=False))
