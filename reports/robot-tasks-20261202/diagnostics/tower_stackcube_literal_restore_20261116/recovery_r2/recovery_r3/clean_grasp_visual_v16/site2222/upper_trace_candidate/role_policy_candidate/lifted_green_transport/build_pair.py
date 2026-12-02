"""Produce the candidate with the running pair module as its exact parent."""
from pathlib import Path
import hashlib

here = Path(__file__).resolve().parent
root = here.parents[3]
parent = root / 'transport_research_20261122/phase_handoff_candidate/literal_two_placements.py'
body = parent.read_bytes().decode('utf8')
def replace(old, new):
    global body
    assert body.count(old) == 1, old
    body = body.replace(old, new)
replace('import torch\n', 'import torch\nfrom green_carry_reward import GreenCarryReward\n')
replace('  self.env=env\n', '  self.env=env\n  self.upper_carry=GreenCarryReward(env._elapsed_steps)\n')
replace('self.ab.reset(ids);self.ca.reset(ids)', 'self.ab.reset(ids);self.ca.reset(ids);self.upper_carry.reset(ids)')
replace('*,transport=False):', '*,transport=False,upper=None,supported=None):')
replace('  pair._r_v44=result.detach()', '  if upper is not None:\n   result=upper.apply(pair,mapped,supported,result)\n  pair._r_v44=result.detach()')
replace("info['good_current'].bool())", "info['good_current'].bool(),\n                           upper=self.upper_carry,supported=info['phase_current'] & (force.norm(dim=-1)>.05))")
replace('Diagnostic readback of the unmodified base dense result.', 'Diagnostic readback of the active dense result.')
compile(body, 'literal_two_placements', 'exec')
(here/'literal_two_placements.py').write_bytes(body.encode())
print(hashlib.sha256(parent.read_bytes()).hexdigest())
