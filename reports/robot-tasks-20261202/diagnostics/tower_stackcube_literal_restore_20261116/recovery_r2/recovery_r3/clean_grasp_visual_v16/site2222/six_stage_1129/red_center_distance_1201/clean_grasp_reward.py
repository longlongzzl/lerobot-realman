"""RM75 bilateral-grasp and table checks for the two StackCube subtasks."""
import torch
from lift_geometry import bottom_clearance
from original_red_release_score import original_red_release_score

def score_pair(pair, obs, action, info, formula, *, carry_contrast=False):
    clean_grasp = info['is_cubeA_grasped'] & ~info['touching_table']
    mapped = dict(info, is_cubeA_grasped=clean_grasp)
    score = formula(pair, obs, action, mapped)
    if carry_contrast:
        # The library assigns 4 + place_reward on this exact branch.
        carrying = clean_grasp & ~info['is_cubeA_on_cubeB'] & ~info['success']
        place_reward = score - 4
        score = torch.where(carrying, 3 + 2 * place_reward, score)
        score = original_red_release_score(pair, score, info)
    clearance = bottom_clearance(pair.cube_a.pose, pair.cube_half_sizes)
    low_carry = clean_grasp & (clearance <= .04) & ~info['is_cubeA_on_cubeB']
    return score - low_carry.to(score.dtype)

def table_cost(touching_table):
    return 2.0 * touching_table.float()
