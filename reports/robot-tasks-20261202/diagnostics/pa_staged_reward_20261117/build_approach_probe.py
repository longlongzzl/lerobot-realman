from pathlib import Path
import base64
old='pa_cp3062_roi_diagnostic_22_20261126_r2'
new='pa_cp3062_approach_probe_22_20261126_r1'
s=Path('roi_stage_template.py').read_text().replace(old,new).replace('15360','5120').replace("modes=['original','fixed_center','true_box']","modes=['true_box']").replace('__PAYLOAD__',base64.b64encode(Path('approach_probe.py').read_bytes()).decode())
Path('stage_approach_probe.py').write_text(s,encoding='ascii')
s=Path('register_pa_cp3062_roi_diagnostic_22_remote.py').read_text(encoding='utf-8-sig').replace(old,new).replace('15360','5120').replace('matched original, fixed center and true object box','true box with offline masked RGB action probes')
Path('register_approach_probe.py').write_text(s,encoding='ascii')
