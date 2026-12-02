"""User-selected DoorOpen success v2: remove only CURRENT gripper contact.

Load in a fresh evaluation process after the pinned V59 task import. Existing
policy weights, physics, controller, phase/contact diagnostics and reward
functions are preserved. Historical results must keep their original version.
"""
from functools import wraps

PROTOCOL_VERSION = 'dooropen_v59_no_current_contact_v1'
REQUIRED_LOG_FIELDS = (
    'success', 'legacy_contact_success', 'door_angle',
    'press_then_push_unlocked', 'valid_inside_unlock_now',
    'door_latch_released_once', 'push_forbidden_contact_now',
    'push_gripper_contact_now', 'return_complete',
)


def success_without_current_contact(door_open, unlock_seen, unlock_now,
                                    latch_released_once, forbidden_now):
    """Exactly the old success conjunction with its contact operand removed."""
    return (door_open & unlock_seen & (unlock_now | latch_released_once)
            & ~forbidden_now)


def apply_to_class(task_class):
    """Process-local change; never patch site-packages or a running worker."""
    installed = getattr(task_class.evaluate, '_dooropen_success_protocol', None)
    if installed == PROTOCOL_VERSION:
        return task_class
    if installed is not None:
        raise RuntimeError('another success protocol is already installed')
    original_evaluate = task_class.evaluate

    @wraps(original_evaluate)
    def evaluate(self):
        info = original_evaluate(self)
        old_success = info['success'].clone()
        success = success_without_current_contact(
            info['door_angle'] >= self.door_open_threshold,
            info['press_then_push_unlocked'].bool(),
            info['valid_inside_unlock_now'].bool(),
            self.door_latch_released_once.bool(),
            info['push_forbidden_contact_now'].bool(),
        )
        info['legacy_contact_success'] = old_success
        info['legacy_wrong_contact_opened'] = info['wrong_contact_opened'].clone()
        info['door_latch_released_once'] = self.door_latch_released_once.clone()
        info['success_no_current_contact'] = success.clone()
        info['qualified_open_success'] = success.clone()
        info['success'] = success.clone()
        info['sim2real_success'] = success.clone()
        info['wrong_contact_opened'] = info['physical_success'] & ~success
        return info

    evaluate._dooropen_success_protocol = PROTOCOL_VERSION
    task_class.evaluate = evaluate
    return task_class


def install():
    """Apply before gym.make in a NEW process using the pinned V59 runtime."""
    from mani_skill.envs.tasks.digital_twins.so101_arm_with_two_cameras import RM75_open_door_v59
    from mani_skill.utils.registration import REGISTERED_ENVS
    cls = REGISTERED_ENVS['RM75PressThenPushSoftForce-v1'].cls
    if cls.__module__ != RM75_open_door_v59.__name__:
        raise RuntimeError('expected the pinned V59 registered class')
    return apply_to_class(cls)
