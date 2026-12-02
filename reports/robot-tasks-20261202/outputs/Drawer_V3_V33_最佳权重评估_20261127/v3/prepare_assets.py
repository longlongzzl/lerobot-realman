"""Normalize the supplied millimetre STL files into drawer-link coordinates."""
from pathlib import Path
import struct
import numpy as np

SOURCE = Path(r"D:\robot_simtoreal\chouti")
OUT = Path(__file__).resolve().parent / "drawer_asset"
OUT.mkdir(parents=True, exist_ok=True)

def load_binary_stl(path: Path):
    data = path.read_bytes()
    count = struct.unpack_from("<I", data, 80)[0]
    tris = np.empty((count, 3, 3), dtype=np.float64)
    for i in range(count):
        tris[i] = np.frombuffer(data, dtype="<f4", count=9, offset=84 + 50 * i + 12).reshape(3, 3)
    return tris

def save_binary_stl(path: Path, tris: np.ndarray, label: str):
    header = ("Codex normalized " + label).encode("ascii")[:80].ljust(80, b"\0")
    chunks = [header, struct.pack("<I", len(tris))]
    for tri in tris.astype(np.float32):
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        normal /= max(float(np.linalg.norm(normal)), 1e-12)
        chunks.append(struct.pack("<12fH", *(normal.tolist() + tri.reshape(-1).tolist()), 0))
    path.write_bytes(b"".join(chunks))

def transform(src, dst, fn, reverse=False):
    tri = load_binary_stl(SOURCE / src)
    tri = fn(tri) * 0.001
    if reverse:
        tri = tri[:, [0, 2, 1], :]
    save_binary_stl(OUT / dst, tri, dst)

BODY_CX = (9.518121719360352 + 128.51812744140625) / 2
BODY_Y0 = 138.988037109375
def cabinet(a):
    return np.stack((a[..., 0] - BODY_CX, a[..., 2], a[..., 1] - BODY_Y0), axis=-1)

def drawer_fn(a):
    lo = a.reshape(-1, 3).min(0); hi = a.reshape(-1, 3).max(0)
    return np.stack((a[..., 0] - (lo[0] + hi[0]) / 2, -(a[..., 1] - lo[1]), a[..., 2]), axis=-1)

N = np.array([0.8829478728, -0.4694710362])
T = np.array([0.4694710362, 0.8829478728])
HANDLE_T_MID = 98.12847243
HANDLE_MOUNT_PLANE = 25.52537585
def handle_fn(a):
    xy = a[..., :2]
    along = xy @ T
    normal = xy @ N
    return np.stack((along - HANDLE_T_MID, HANDLE_MOUNT_PLANE - normal, a[..., 2] - 2.80009 + 24.85), axis=-1)

transform("서랍본체.stl.stl", "cabinet.stl", cabinet, reverse=True)
transform("서랍.stl.stl", "upper_drawer.stl", drawer_fn, reverse=True)
transform("서랍(하단).stl.stl", "lower_drawer.stl", drawer_fn, reverse=True)
transform("抽屉把手_加长版_突出24mm_孔距31.5mm.stl", "handle.stl", handle_fn, reverse=False)

for p in sorted(OUT.glob("*.stl")):
    tri = load_binary_stl(p)
    lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
    print(p.name, "bounds_m=", lo.tolist(), hi.tolist(), "triangles=", len(tri))
