"""Expose the existing three named predicted RGB boxes to the Stack actor."""
import weakref

import torch
from torch import nn
from torch.nn import functional as F


def actor_box_features(detector):
    boxes = detector.last_pred_bboxes_float.detach()
    visible = detector.last_vis.detach()
    if boxes.shape[1:] != (3, 4) or visible.shape != boxes.shape[:2]:
        raise ValueError("Expected gripper, moving cube and support box in RGB")
    y0, x0, y1, x1 = boxes.unbind(-1)
    return torch.stack(((x0 + x1) / 128 - visible, (y0 + y1) / 128 - visible,
                        (x1 - x0) / 128, (y1 - y0) / 128, visible), dim=-1).flatten(1)


def with_actor_boxes(parent):
    class StackActorWithBoxes(parent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            first = self.actor_mean[0]
            if not isinstance(first, nn.Linear):
                raise ValueError("Expected an affine policy input layer")
            # As in Tower, the projection begins at zero and learns in PPO.
            self.box_to_actor = nn.Parameter(first.weight.new_zeros(first.out_features, 15))
            owner = weakref.ref(self)

            def add_box_input(module, args, hidden):
                agent = owner()
                detector = agent.feature_net.extractors["rgb_0"].roi_predictor
                features = actor_box_features(detector)
                if features.shape[0] != hidden.shape[0]:
                    raise ValueError("Camera and actor batch mismatch")
                return hidden + F.linear(features.to(hidden.dtype), agent.box_to_actor)

            first.register_forward_hook(add_box_input)

    return StackActorWithBoxes
