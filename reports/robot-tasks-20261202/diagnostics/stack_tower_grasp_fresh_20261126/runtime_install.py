"""Process-private registration for the new 320-control Stack+HOME task."""
import sys
from pathlib import Path
TASK='RM75StackTowerGrasp-v1'
_INSTALLED_BANK=None

def reconfigure_seed(seed,iteration):
    return (int(seed)*100000+int(iteration)) % (2**32)

def stack_private_info(info):
    import torch
    state=torch.cat([info['cubeA_pose'],info['cubeB_pose'],info['tcp_pose']],-1)
    assert state.shape[-1]==21,('Stack critic state width',state.shape)
    return state

def install(bank_path):
    global _INSTALLED_BANK
    bank_path=str(Path(bank_path).resolve())
    if _INSTALLED_BANK is not None:
        if _INSTALLED_BANK!=bank_path:
            raise RuntimeError('cannot rebind curriculum bank inside a live process')
        return TASK
    import v44_entrypoint,std_patch,material_patch_train,abs_gripper,task_patch
    v44_entrypoint.install();std_patch.install();material_patch_train.install();abs_gripper.install()
    base=sys.modules['stack_cube_5cm_v44_source'].RM75StackCubeEnv
    task_patch.install(base,bank_path)
    import stack_grasp_reward
    stack_grasp_reward.install(base)
    print('STACK_GRASP_CAPTURE_ACTIVE',flush=True)
    from mani_skill.utils.registration import register_env
    @register_env(TASK,max_episode_steps=320)
    class StackAbsRetryHome(base):
        pass
    from mani_skill.vector.wrappers import gymnasium as vector
    original=vector.get_infos
    def infos(env_id,info):
        # ZZ's installed get_infos has no standard RM75StackCube branch.
        # Build the frozen trainer's same 21 values from pre-reset info.
        return stack_private_info(info) if env_id==TASK else original(env_id,info)
    vector.get_infos=infos
    _INSTALLED_BANK=bank_path
    return TASK
