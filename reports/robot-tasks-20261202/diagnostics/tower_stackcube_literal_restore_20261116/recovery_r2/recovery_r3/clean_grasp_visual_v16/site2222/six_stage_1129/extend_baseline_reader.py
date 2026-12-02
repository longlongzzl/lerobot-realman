from pathlib import Path
h=Path(__file__).resolve().parent
f=h/'contact_replay_stage22.txt'
s=f.read_text('utf8')
i=s.index("ev=obj(D/'artifacts/native'")
j=s.index('fixed=longspec',i)
block=s[i:j]
s=s[:i]+"""baseline=group.startswith('baseline_')
if baseline:
    folder=D.parent/'diag_tower_prior_sixstage_controls_22_20261130'
    source=obj(folder/'source.json')
    cp=folder/'baseline_actor.pt'
    assert sha(cp)==source['file_sha'] and source['model']=='90d9fe4b7552ae90589568c872735a38986755c5c435ec69f80f4ccc541947f2'
    assert IT==2441 and source['original_sha']=='b924dc09ee06c826e8c45f3037584660635068f7826a448f3ed4a3cbebe3afd8'
    ev={'model_digest':source['model']}
    assert obj(D/'artifacts/native/NATIVE_REWARD_GATE.json')['passed']
else:
"""+''.join('    '+l for l in block.splitlines(keepends=True))+s[j:]
s=s.replace("if group=='fixed' else unseen","if group.endswith('fixed') else unseen").replace("group=group,model_digest=","group=group.split('_')[-1],model_digest=")
s=s.replace("recipe=dict(id=", "if baseline:method='Previous frozen PPO under identical six-stage HOME evaluation and per-episode contact scoring'\nrecipe=dict(id=")
f.write_text(s,'utf8')
f=h/'build_contact_replay22.py'
s=f.read_text('utf8').replace("('fixed','heldout')","('fixed','heldout','baseline_fixed','baseline_heldout')")
f.write_text(s,'utf8')

