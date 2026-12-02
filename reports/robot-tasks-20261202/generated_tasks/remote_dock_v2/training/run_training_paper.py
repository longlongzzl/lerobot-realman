"""Enter the canonical PPO learner after the independent native audit."""
import os
import sys
import traceback

from first_update_probe import bind
from paper_entry import main, ppo_rgb

hook = bind(ppo_rgb)
rc = 0
try:
    main()
except BaseException:
    traceback.print_exc()
    rc = 1
finally:
    hook.remove()
sys.stdout.flush()
sys.stderr.flush()
os._exit(rc)
