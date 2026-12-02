from pathlib import Path
import hashlib,json
from analyze import d
r=json.loads((d/'learning_outcome.json').read_text())
assert set(r['learning'])=={'r1','r2','r3'}
for name,sha in r['files_sha256'].items():
    assert hashlib.sha256((d/name).read_bytes()).hexdigest()==sha
for branch in ('r2','r3'):
    b=r['learning'][branch]
    assert b['steps']==65536 and b['ordinary_final_n']==32
    assert all(b['matched_same_seed'].values())
    assert b['checkpoint']['sha256']==b['completed']['checkpoint_sha']
    assert len([k for k in b['by_evaluation'] if '8259840' in k])==2
    assert sum(b['each_round_updates'])==b['updates']
assert r['baseline']['reference']['counts']['strict_open_sequence_retained']==16
assert all(v for k,x in r['reward_correction'].items() for v in x['same_trajectory'].values())
assert all(r['matched_learning']['prior_ordinary'].values()) and r['matched_learning']['first_batch_reset_counts_match']
print(json.dumps({rev:dict(updates=r['learning'][rev]['updates'],evaluated=r['learning'][rev]['ordinary_final_n'],outcomes=r['learning'][rev]['ordinary_final_counts'],training_groups=r['learning'][rev]['training_start_groups']) for rev in ('r2','r3')}))
