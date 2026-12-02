import sys,importlib.util
from pathlib import Path
root=Path(r'D:/codex_project/机器人')
path=root/'diagnostics/stack_deploy_20261031/remote.py'
spec=importlib.util.spec_from_file_location('robot_project_transport',path)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.R=Path(r'D:\codex_project\机器人\diagnostics\pick_home_reward_trial_20261201')
m.run('7009',sys.argv[1])

