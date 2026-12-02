from pathlib import Path
from compare_platform import load
h=Path(__file__).resolve().parent
s=(h/'centered_flight_candidate.py').read_text('utf8')
old='        reach = (1 - torch.tanh(5 * pick_distance)) * (.35 + .65 * openness)'
new='''        # The same measured aperture arms the close phase. Once open enough,
        # approach credit only increases by getting closer to the active cube.
        approach_open = (openness / .70).clamp(max=1.)
        reach = (1 - torch.tanh(5 * pick_distance)) * (.35 + .65 * approach_open)'''
assert s.count(old)==1
(h/'open_plateau_reward.py').write_text(s.replace(old,new),'utf8')
base=load('source_for_port')[2]['verify_six_stage.py'].decode()
i=base.index('    tcp[:,2]=.16')
test=base[:i]+'''
    # All lanes follow the same approach while we vary only the physical aperture.
    tcp.copy_(red.pose.p);tcp[:,2]+=.050
    apertures=torch.tensor([.30,.55,.70,.85,.99])
    jaw[:,7]=(1-apertures)*.91
    step()
    lower=u._stack_pairs.potential.clone()
    assert lower[0]<lower[1]<lower[2] and torch.allclose(lower[2:],lower[2].expand(3),atol=1e-6)
    assert not u._stack_pairs.aligned.any()
    tcp[:,2]-=.012
    getter=step()
    assert (getter>0).all() and torch.allclose(getter[2:],getter[2].expand(3),atol=1e-6)
    # Align fully open, then close to different measured apertures without moving.
    jaw[:,7]=0.;tcp.copy_(red.pose.p);tcp[:,2]+=.012;step()
    assert u._stack_pairs.aligned.all()
    jaw[:,7]=(1-apertures)*.91
    closed=step()
    assert (closed[:-1]>closed[1:]).all() and (closed>0).all()
    # Off-target closure cannot earn alignment or held-transport credit.
    u._stack_pairs.reset(torch.arange(n))
    tcp.copy_(red.pose.p);tcp[:,2]+=.050
    jaw[:,7]=0.;step();jaw[:,7]=.91
    assert (step()<0).all() and not u._stack_pairs.aligned.any()
    return dict(passed=True,CPU_only=True,apertures=apertures.tolist(),
                approach_potential=lower.tolist(),aligned_close_rewards=closed.tolist(),
                equal_above_threshold=True,approaching_is_rewarded=True,premature_closure_debits=True)
if __name__=='__main__':print(json.dumps(verify()))
'''
compile(test,'verify','exec')
(h/'verify_open_plateau.py').write_text(test,'utf8')

