"""Check ordered physical transitions and adverse contacts with the deployed reward."""
import json
from check_physical_stack import run
from verify_six_stage import verify


def check():
    transitions = run()
    expected = [1, 2, 3, 4, 5, 6]
    assert transitions['sequence'] == expected
    assert transitions['handed_off'] and transitions['full_stable20']
    assert transitions['collision_ticks'] == 0
    batch = verify()
    assert batch['partial_reset'] and batch['repeated_reads'] and batch['early_drop_rejected']
    return dict(passed=True,ordered_sequence=transitions['sequence'],
                physical_controls=transitions['control_steps'],fixture=batch)


if __name__=='__main__':
    print(json.dumps(check()))

