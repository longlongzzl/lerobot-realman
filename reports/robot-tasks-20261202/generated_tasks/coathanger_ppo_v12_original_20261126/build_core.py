"""Export only the verified V12 task's reward functions and physical measurements."""
import ast
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference/RM75_coathanger.py"
DIGEST = "a7ee4ee187d0e1e2a104b7f1f4428cb33102fb1527462ac7af6d5ec2b1d24e04"
METHODS = {"_world_point_from_actor", "_compute_hang_metrics", "_after_control_step",
           "evaluate", "compute_dense_reward", "compute_normalized_dense_reward"}
CONSTANTS = {"HANGER_BOUNDS_MIN_MM", "HANGER_BOUNDS_MAX_MM", "HOOK_SEAT_LOCAL",
             "HANGER_HALF_EXTENTS", "HANGER_HOOK_QUERY_LOCAL", "HANGER_GRASP_QUERY_LOCALS",
             "HANGER_GRASP_TANGENT_LOCALS", "HANGER_PAD_CENTER_Z_OFFSET",
             "GRIPPER_PAD_CENTER_Z_ABOVE_TCP", "HANGER_TCP_PREGRASP_Z_OFFSET",
             "GRIPPER_OPEN_WIDTH", "GRIPPER_CLOSED_WIDTH"}

def export():
    raw = REFERENCE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DIGEST
    source = raw.decode("utf8").splitlines(keepends=True)
    def segment(node):
        return "".join(source[node.lineno-1:node.end_lineno])
    nodes = ast.parse(raw).body
    task = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == "RM75CoatHangerOnPegboardEnv")
    selected = []
    for n in nodes:
        target = n.targets[0] if isinstance(n, ast.Assign) else n.target if isinstance(n, ast.AugAssign) else None
        if isinstance(target, ast.Name) and target.id in CONSTANTS:
            selected.append(n)
        elif isinstance(n, ast.FunctionDef) and n.name == "_rotate_vectors":
            selected.append(n)
    methods = [n for n in task.body if isinstance(n, ast.FunctionDef) and n.name in METHODS]
    assert len(selected) == len(CONSTANTS) + 2 and len(methods) == len(METHODS)
    header = '"""Verbatim selections from the SHA-256 verified V12 source. See build_core.py."""\nfrom typing import Any, Dict\nimport numpy as np\nimport torch\n\n'
    return header + "\n".join(map(segment, selected)) + "\n\nclass V12:\n" + "\n".join(map(segment, methods))

if __name__ == "__main__":
    (HERE / "v12_reward_core.py").write_bytes(export().encode("utf8"))
