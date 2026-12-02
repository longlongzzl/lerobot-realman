from pathlib import Path
import ast,hashlib
d=Path(__file__).resolve().parent
def instrument(s):
    q=ast.parse((d/'queue_paired_flight.py').read_text('utf8'))
    paired=next(x.value.value for x in q.body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','')=='native_code')
    candidate=(d/'centered_flight_candidate.py').read_text('utf8')
    a=paired.index('    from literal_two_placements import StackCubeTwoPlacements\n',paired.index('    green_touched='))
    b=paired.index('    first_actions=[]',a)
    init=paired[a:b].replace('    from centered_flight_candidate import StackCubeTwoPlacements as Proposed','    candidate_namespace={}\n    exec('+repr(candidate)+',candidate_namespace)\n    Proposed=candidate_namespace["StackCubeTwoPlacements"]')
    p=paired.index('            # The PPO actor sees')
    step=paired[p:paired.index('            charged=active',p)]
    j=paired.index('    assert not (pair_ever[0]')
    score=paired[j:paired.index("    scene['reward_counts']",j)]
    for match,add in [('    first_actions=[]',init),('            charged=active',step),("    scene['reward_counts']",score)]:
        assert s.count(match)==1
        s=s.replace(match,add+match)
    return s

