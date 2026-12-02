"""Dependency-free geometry and empirical reset schema. No simulator imports."""
import json
import math
from pathlib import Path

SIDES = {'A': .04, 'B': .05, 'C': .03}
DENSITY = {'A': 800., 'B': 264., 'C': 800.}
SPAWN = (.15, .35, -.05, .15)


def corners(xy, yaw, side):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(xy[0] + c*x-s*y, xy[1]+s*x+c*y)
            for x, y in [(-side/2,-side/2), (side/2,-side/2),
                         (side/2,side/2), (-side/2,side/2)]]


def separated(xy1, yaw1, side1, xy2, yaw2, side2, margin=.001):
    """SAT for yawed squares; margin is a required projected gap in metres."""
    a, b = corners(xy1, yaw1, side1), corners(xy2, yaw2, side2)
    for angle in (yaw1, yaw1+math.pi/2, yaw2, yaw2+math.pi/2):
        axis = (math.cos(angle), math.sin(angle))
        pa = [x*axis[0]+y*axis[1] for x,y in a]
        pb = [x*axis[0]+y*axis[1] for x,y in b]
        if max(pa)+margin <= min(pb) or max(pb)+margin <= min(pa):
            return True
    return False


def yaw(q):
    w,x,y,z = q
    return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def load_offsets(path):
    """Joint empirical rows; world/base xy in metres, radians, wxyz poses.

    Canonical row: b_xy, b_yaw, a_rel_xy (B local frame), a_rel_yaw.
    Also accepts a_pose/b_pose (7-element xyz+wxyz) from eval output.
    Container: rows or samples, optionally rows with nested samples.
    Optional success/valid=false rows are excluded, never geometrically clipped.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError('Missing measured tower4 pi1_offsets.json: '+str(path))
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    meta = data if isinstance(data, dict) else {}
    if meta.get('side_lengths_m', SIDES) != SIDES:
        raise ValueError('Offsets were not measured with A=.04 B=.05 C=.03')
    rows = data if isinstance(data, list) else data.get('samples', data.get('rows'))
    if not isinstance(rows, list):
        raise ValueError('Expected rows/samples list')
    flat = []
    for row in rows:
        if isinstance(row, dict) and 'samples' in row:
            flat.extend(dict(sample, seed=sample.get('seed', row.get('seed')))
                        for sample in row['samples'])
        else:
            flat.append(row)
    out = []
    for row in flat:
        if not isinstance(row, dict):
            raise ValueError('Each empirical row must be an object')
        if not row.get('valid', row.get('success', True)):
            continue
        if all(k in row for k in ('xy_m','yaw_rad','base_yaw_rad','relative_yaw_rad','b_xy')):
            # Eval schema: xy_m is world-frame A-minus-B offset; yaw_rad is
            # A's world yaw; relative_yaw_rad=A yaw minus B yaw (mod 2pi).
            by = float(row['base_yaw_rad'])
            ay = float(row['yaw_rad']); rel = float(row['relative_yaw_rad'])
            if abs(math.atan2(math.sin(ay-by-rel),math.cos(ay-by-rel))) > 1e-4:
                raise ValueError('Inconsistent measured yaw_rad/base_yaw_rad/relative_yaw_rad')
            dx,dy = row['xy_m']
            r = dict(b_xy=row['b_xy'],b_yaw=by,
                     a_rel_xy=[math.cos(by)*dx+math.sin(by)*dy,
                               -math.sin(by)*dx+math.cos(by)*dy],a_rel_yaw=rel)
        elif 'a_pose' in row and 'b_pose' in row:
            a,b = row['a_pose'],row['b_pose']
            if len(a)!=7 or len(b)!=7:
                raise ValueError('a_pose/b_pose must be xyz+wxyz')
            by = yaw(b[3:]); dx,dy = a[0]-b[0],a[1]-b[1]
            r = dict(b_xy=b[:2], b_yaw=by,
                     a_rel_xy=[math.cos(by)*dx+math.sin(by)*dy,
                               -math.sin(by)*dx+math.cos(by)*dy],
                     a_rel_yaw=yaw(a[3:])-by)
        else:
            r = {key: row[key] for key in ('b_xy','b_yaw','a_rel_xy','a_rel_yaw')}
        values = [*r['b_xy'], r['b_yaw'], *r['a_rel_xy'], r['a_rel_yaw']]
        if len(r['b_xy'])!=2 or len(r['a_rel_xy'])!=2 or not all(math.isfinite(float(v)) for v in values):
            raise ValueError('Invalid empirical xy/yaw values')
        # Preserve the existing lower-intact criterion, do not silently truncate data.
        if math.hypot(*r['a_rel_xy']) >= .02:
            raise ValueError('Measured row violates old lower-intact xy criterion')
        r['seed'] = row.get('seed'); out.append(r)
    if not out:
        raise ValueError('No valid measured samples')
    return out, meta


def world_a(row):
    x,y = row['a_rel_xy']; c,s = math.cos(row['b_yaw']),math.sin(row['b_yaw'])
    return [row['b_xy'][0]+c*x-s*y, row['b_xy'][1]+s*x+c*y]
