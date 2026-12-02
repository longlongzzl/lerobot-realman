from pathlib import Path
import subprocess,base64
d=Path(__file__).resolve().parent
s=(d.parent/'pen_aligned_reward_20261127/stage.template').read_text()
s=s.replace('pen_aligned_reward_20261127_r1','pen_oracle_transfer_20261129_r1').replace('23920','9568').replace('c[0]!=4','c[0]!=5')
s=s.replace('PROBE_BLOB',base64.b64encode((d/'frozen.py').read_bytes()).decode())
extra="s=replace(s,' cache_preflight.install()', \" __import__('oracle').install()\\n cache_preflight.install()\")\n"
s=s.replace('p.write_text(s)',extra+'p.write_text(s)')
i=s.index('# Compile')
edits="p=W/'paper_bound.py'\ns=replace(p.read_text(),'roi_mask = _bboxes_to_roi_mask(pred_bboxes, H, W)','assert gt_bboxes is not None and gt_bboxes.shape==pred_bboxes.shape\\n        roi_mask = _bboxes_to_roi_mask(gt_bboxes.long(), H, W)')\np.write_text(s)\n"
for n in ['paired.py','oracle.py']:
 edits+="(W/"+repr(n)+").write_bytes(base64.b64decode("+repr(base64.b64encode((d/n).read_bytes()).decode())+"))\n"
s=s[:i]+edits+s[i:]
p='/data4/py/pen_oracle_transfer_inputs_20261129/model.pt';h='3a46b22fd17233b0b1ac54da0658bf1d1fbde5e8f48ffb7f76b66e6669f9f43a'
s=s.replace("a=dict(id=W.name","a=dict(transfer_model="+repr(p)+",transfer_hash="+repr(h)+",id=W.name")
compile(s,'remote','exec')
subprocess.run(['D:/Program Files/Git/usr/bin/ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-p','2222','py@166.111.86.36','/usr/bin/python3 -'],input=s.encode(),check=True)
