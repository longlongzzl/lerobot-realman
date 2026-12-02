"""Monochrome print materials and physically compatible, uniformly scaled parts."""
import numpy as np

BLACK = (.015, .065)
WHITE = (.68, .92)

def dock_colors(draw):
    light = draw[:, 0] >= .5
    low = np.where(light, WHITE[0], BLACK[0])
    high = np.where(light, WHITE[1], BLACK[1])
    level = low + (high-low)*draw[:, 1]
    return np.column_stack((level,level,level,np.ones_like(level))).astype(np.float32)

def dock_scales(remote, draw):
    # Deepest part of the printed socket is 35 x 52 mm. Include the
    # raised buttons in the controller thickness, preserving 2 mm per side.
    lower=np.maximum(.90,np.maximum((29.2*remote+4.)/35.,(42.*remote+4.)/52.))
    return lower+(1.10-lower)*draw
