"""Monochrome print materials and physically compatible, uniformly scaled parts."""
import numpy as np

WHITE = .86

def dock_colors(draw):
    rgba = np.full((len(draw),4), WHITE, dtype=np.float32)
    rgba[:,3] = 1.
    return rgba

def dock_scales(remote, draw):
    # Deepest part of the printed socket is 35 x 52 mm. Include the
    # raised buttons in the controller thickness, preserving 2 mm per side.
    lower=np.maximum(.90,np.maximum((29.2*remote+4.)/35.,(42.*remote+4.)/52.))
    return lower+(1.10-lower)*draw
