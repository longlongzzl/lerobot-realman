from pathlib import Path
import json
p=Path('/data4/py/codex_tower_green_postlift_red_topple_s1_2222_20261127_r1')
print(json.dumps({f: [l for l in (p/f).read_text().splitlines() if any(k in l for k in ('CPU_','proof','phase_handoff','factory','source_sha','v19','repair','reference_gate','require','payload_pins','fixture'))][:35] for f in ['site_entry.py','long_entry.py','native_phase_preflight.py']}))
