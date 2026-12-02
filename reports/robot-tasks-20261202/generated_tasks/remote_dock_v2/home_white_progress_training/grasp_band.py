"""Approach and pinch reward for a physically usable region of the remote's sides."""
import torch
from side_grip import target_local_pad_height

def grasp_band_reward(x):
    s=x['scale']; along=x['mid_long']/s; across=x['mid_width']/s; above=x['mid_up']/s-target_local_pad_height(x)
    # Commissioning seats the remote from both the middle and the upper half. A
    # fingertip contacting anywhere within this interval can clear the 62 mm rim.
    off_long=torch.relu(-along)+torch.relu(along-.044)
    planar=torch.hypot(off_long,across)
    near_plane=torch.exp(-25*planar)
    jaw=x['jaw_align'].clamp(0,1)
    az_ready=((jaw-.55)/.40).clamp(0,1)
    descent=near_plane*az_ready
    target_height=.052*(1-descent)
    vertical=torch.exp(-38*(above-target_height).abs())
    band_distance=torch.sqrt(planar.square()+above.square())
    near=torch.exp(-7*band_distance)
    # Visible pad centres are outside the finger surfaces. In the verified nominal
    # closure they measure 53 mm across a 42 mm remote.
    contact_span=.042*s+.011
    opened=((x['span']-contact_span)/.030).clamp(0,1)
    closed=torch.exp(-80*(x['span']-contact_span).abs())
    seal=torch.exp(-64*planar-64*above.abs())*az_ready
    aperture=(1-seal)*opened+seal*closed
    centred=near_plane*(.55*jaw.square()+.75*vertical+.50*aperture)
    contact=.4*seal*x['one_side'].float()
    return 1.55*near-2.8*band_distance.clamp(max=.8)+centred+contact


def held_lift_reward(x, status, approach):
    """Give the first few millimetres of real load transfer a measurable payoff."""
    scale = x['scale']
    rise = (x['height'] / scale - .014).clamp_min(0.)
    weight = x['remote_weight_n']
    unloaded = (1. - x['object_table'] / weight).clamp(0., 1.)
    contact_time = status['hold_steps']
    sustained = (contact_time.float() / 12.).clamp(0., 1.)
    first_cm = (rise / .012).clamp(0., 1.)
    remaining = ((rise - .012) / .076).clamp(0., 1.)
    # Transient contacts can start a grasp. The lift feedback requires both
    # fingers to remain in valid contact for the same three steps used in scoring.
    loaded = 4.0 + .45 * sustained + .85 * unloaded + 1.55 * first_cm + 1.15 * remaining
    return torch.where(contact_time >= 3, loaded, approach + .18 * contact_time)
