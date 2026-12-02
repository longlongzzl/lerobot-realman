import base64
from pathlib import Path
gui = Path('cp3062_roi_diagnostic.py')
template = Path('roi_stage_template.py').read_text(encoding='ascii')
source = Path('register_pa_cp3062_policy_rgb_22_remote.py').read_text(encoding='utf-8-sig')
gui.write_bytes(gui.read_bytes().replace(b'object_pose = to_array(env.obj.pose.raw_pose) if hasattr(env, "obj") else None', b'pose = getattr(getattr(env, "obj", None), "pose", None)\n            object_pose = to_array(pose.raw_pose) if pose is not None else None'))
Path('stage_pa_cp3062_roi_diagnostic_22_remote.py').write_text(template.replace('__PAYLOAD__', base64.b64encode(gui.read_bytes()).decode('ascii')), encoding='ascii')
source = source.replace('pa_cp3062_policy_rgb_22_20261126_r1','pa_cp3062_roi_diagnostic_22_20261126_r2').replace('VIDEO_PREFLIGHT.json','ROI_PREFLIGHT.json').replace('video preflight','ROI diagnostic preflight').replace('16-env native replay with policy RGB capture','16-env native replay with a single object ROI intervention').replace('重录 就用训练视角。','Frozen audit prompted by missed targets in the training camera').replace('recorded policy RGB input, 5120 evaluation controls and zero learning','matched original, fixed center and true object box, 15360 evaluation controls and zero learning').replace('physical_control_cap\':5120','physical_control_cap\':15360')
Path('register_pa_cp3062_roi_diagnostic_22_remote.py').write_text(source,encoding='utf-8')

