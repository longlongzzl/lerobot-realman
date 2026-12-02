"""Run the saved checkpoint audit on the training host, without GPU allocation."""
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, r"D:\codex_project\机器人\diagnostics\stack_abs_retry_home_20261111\reward_lift_v1")
from transfer_lift_video import run

audit=Path(__file__).with_name("audit_grasp95_checkpoint.py")
result=run("22","TMPDIR=/home/lpy/claude_exp_queue_20261027/stack_pick_grasp95_fresh_22_20261130_r1/tmp CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /home/lpy/baseline_validation_22/venv/bin/python -B -",
           audit,input=audit.read_bytes(),stdout=subprocess.PIPE)
record=json.loads(result.stdout)
audit.with_name("FIRST_UPDATES.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
print(json.dumps(record))




