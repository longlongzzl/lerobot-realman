from pathlib import Path
import base64
draw=Path('build_pa_roi_grid_image.py').read_bytes()
template=Path('pa_roi_postprocess_template.py').read_text(encoding='ascii')
Path('render_pa_cp3062_roi_diagnostic_22_remote.py').write_text(template.replace('__DRAW__',base64.b64encode(draw).decode('ascii')),encoding='ascii')

