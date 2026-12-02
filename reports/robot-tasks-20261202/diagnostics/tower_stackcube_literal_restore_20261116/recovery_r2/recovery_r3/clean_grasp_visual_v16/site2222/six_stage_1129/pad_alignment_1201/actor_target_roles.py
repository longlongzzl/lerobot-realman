"""Use the same StackCube pickup and support roles for both placements in the policy camera."""
import weakref

import torch


def target_role_pixels(rgb, boxes, visible):
    """Red becomes the support, blue the bystander, and green the pickup object in the actor image."""
    _, height, width, channels = rgb.shape
    if rgb.dtype != torch.uint8 or channels != 3:
        raise ValueError('Expected original byte RGB from the training camera')
    confidence = visible[:, 1:4].detach()
    region = boxes[:, 1:4].detach() / confidence.clamp_min(.05).unsqueeze(-1)
    lo_y, lo_x, hi_y, hi_x = [x[:, :, None, None] for x in region.unbind(-1)]
    y = torch.arange(height, device=rgb.device).view(1, 1, height, 1)
    x = torch.arange(width, device=rgb.device).view(1, 1, 1, width)
    inside = (y >= lo_y - 3) & (y <= hi_y + 3) & (x >= lo_x - 3) & (x <= hi_x + 3)
    red, green, blue = rgb.to(torch.int16).unbind(-1)
    dominant = torch.stack(((red - green > 13) & (red - blue > 13),
                            (blue - red > 12) & (blue - green > 10),
                            (green - red > 11) & (green - blue > 10)), dim=1)
    mask = inside & dominant & (confidence[:, :, None, None] > .55)
    result = rgb
    for slot, axes in enumerate(((2, 1, 0), (0, 2, 1), (1, 0, 2))):
        result = torch.where(mask[:, slot, :, :, None], rgb[..., list(axes)], result)
    return result


def with_target_roles(parent):
    if getattr(parent, 'uses_target_roles', False):
        return parent

    class TowerRolePolicy(parent):
        uses_target_roles = True

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._role_inputs = None
            owner = weakref.ref(self)

            def shared_mean(module, inputs, raw_mean):
                return owner()._shared_mean(raw_mean)

            # The existing hook has already bounded the eight Gaussian means.
            self.actor_mean.register_forward_hook(shared_mean)

        def _shared_mean(self, raw_mean):
            if self._role_inputs is None:
                return raw_mean
            obs, private = self._role_inputs
            ids = torch.where(self._select_role_rows(private))[0]
            if not ids.numel():
                return raw_mean

            encoder = self.feature_net.extractors['rgb_0']
            detector = encoder.roi_predictor
            # The native PPO attention and detector losses refer to the original camera.
            # Its latest tensors must still be reachable after the alternate actor forward.
            original_caches = [(module, name, value) for module in self.feature_net.modules()
                               for name, value in vars(module).items() if name.startswith('last_')]
            original_inputs = self._role_inputs
            original_mean = self._action_domain_last_mean
            self._role_inputs = None
            try:
                with torch.no_grad():
                    image = target_role_pixels(obs['rgb_0'][ids], detector.last_pred_bboxes_float[ids],
                                               detector.last_vis[ids])
                policy_obs = {'state': obs['state'][ids], 'rgb_0': image}
                policy_phase = private[ids].clone()
                policy_phase[:, 28] = 0
                upper_mean = super().get_action(policy_obs, policy_phase, deterministic=True, alpha=0)
            finally:
                self._role_inputs = original_inputs
                self._action_domain_last_mean = original_mean
                for module, name, value in original_caches:
                    setattr(module, name, value)
            combined = raw_mean.index_copy(0, ids, upper_mean)
            self._action_domain_last_mean = combined.detach()
            return combined

        def _select_role_rows(self, private):
            return private[:, 28].detach() > .5

        def get_action(self, x, private_state, deterministic=False, alpha=0.0):
            previous = self._role_inputs
            self._role_inputs = (x, private_state)
            try:
                return super().get_action(x, private_state, deterministic=deterministic, alpha=alpha)
            finally:
                self._role_inputs = previous

        def get_action_and_value(self, x, action=None, x_next=None, done=None, private_obs=None,
                                 org_x=None, alpha=0.0, adv=None):
            previous = self._role_inputs
            self._role_inputs = (x, private_obs)
            try:
                return super().get_action_and_value(x, action=action, x_next=x_next, done=done,
                        private_obs=private_obs, org_x=org_x, alpha=alpha, adv=adv)
            finally:
                self._role_inputs = previous

    return TowerRolePolicy
