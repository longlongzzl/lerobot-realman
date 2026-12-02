from pathlib import Path
import subprocess
S="""import numpy as np,json
from pathlib import Path
a=Path('/home/lpy/claude_exp/pa_cp3062_roi_diagnostic_22_20261126_r2/artifacts')
r=np.load(a/'ROI_TRACE.npz')
for i in [2,6,12]:
 print(i+1)
 for t in [0,15,30,60,100,160,240,312]:
  print(t,round(float(r['true_box_finger_distance'][t,i]),3),r['true_box_action'][t,i].round(2).tolist())
"""
print(subprocess.check_output(['/home/lpy/anaconda3/envs/maniskill3/bin/python','-Bc',S]).decode())
