"""Exit safely after a fully closed native SAPIEN process."""
import os
import sys
import traceback

from paper_entry import main

try:
    main()
except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
