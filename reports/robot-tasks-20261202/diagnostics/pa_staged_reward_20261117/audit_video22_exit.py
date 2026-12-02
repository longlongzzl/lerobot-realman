from pathlib import Path
import json
q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue');w=Path('/home/lpy/claude_exp/pa_closed20_video_20261130_r1')
print((q/(w.name+'.result.json')).read_text())
print((w/'guard.log').read_bytes()[-650:].decode(errors='replace'))
