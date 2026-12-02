"""Static invariants that do not require ManiSkill."""
from pathlib import Path
import math
import struct
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
ASSET = ROOT / "drawer_asset"

def bounds(path):
    b = path.read_bytes(); n = struct.unpack_from("<I", b, 80)[0]
    points = []
    for i in range(n):
        points.extend(struct.unpack_from("<9f", b, 84 + i * 50 + 12))
    xyz = list(zip(points[0::3], points[1::3], points[2::3]))
    lo = [min(p[i] for p in xyz) for i in range(3)]
    hi = [max(p[i] for p in xyz) for i in range(3)]
    return lo, hi

def main():
    tree = ET.parse(ASSET / "drawer.urdf")
    root = tree.getroot()
    joints = {j.attrib["name"]: j for j in root.findall("joint")}
    assert joints["door_joint"].attrib["type"] == "prismatic"
    assert joints["door_joint"].find("axis").attrib["xyz"] == "0 1 0"
    assert math.isclose(float(joints["door_joint"].find("limit").attrib["upper"]), 0.080)
    handle_lo, handle_hi = bounds(ASSET / "handle.stl")
    assert handle_hi[1] - handle_lo[1] > 0.011
    assert handle_hi[2] - handle_lo[2] > 0.005
    env_text = (ROOT / "RM75_open_upper_drawer.py").read_text(encoding="utf-8")
    assert 'register_roi_links("gripper"' in env_text
    assert 'register_roi("handle"' in env_text
    assert 'register_roi("object"' not in env_text
    assert 'register_roi("door"' not in env_text
    print("AUDIT_OK", {"joint_limit_m": 0.08, "success_m": 0.06, "roi": ["gripper", "handle"]})

if __name__ == "__main__":
    main()

