from pathlib import Path
import json
q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue');name='pa_closed20_mixed_video_20261201_r1';w=Path('/home/lpy/claude_exp')/name
print(json.dumps(dict(result=json.loads((q/(name+'.result.json')).read_text()) if (q/(name+'.result.json')).exists() else None,trace_bytes=(w/'artifacts/physical_frames.pt').stat().st_size,lanes=json.loads((w/'artifacts/LANES.json').read_text()))))
