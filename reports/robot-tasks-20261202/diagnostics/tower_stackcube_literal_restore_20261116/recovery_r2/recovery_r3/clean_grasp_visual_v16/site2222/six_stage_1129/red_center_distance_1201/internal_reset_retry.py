"""An internal settling retry must not consume a logical reconfigure tick.

The first reset keeps original framework admission and schedule. Only an
already-started logical reset's selective retry temporarily suppresses scene
rebuild; its post-first-reset counter is restored even on an exception.
"""
from contextlib import contextmanager

@contextmanager
def internal_retry_scope(env,is_internal_retry):
 if not is_internal_retry:
  yield
  return
 frequency=env.reconfiguration_freq
 remaining=env._reconfig_counter
 env.reconfiguration_freq=0
 try:
  yield
 finally:
  env.reconfiguration_freq=frequency
  env._reconfig_counter=remaining
