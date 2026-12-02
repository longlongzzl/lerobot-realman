"""Route the actor using a recorded handoff bit alongside its original 22 robot measurements."""
from actor_target_roles import with_target_roles


def robot_observation(obs):
    state = obs['state']
    if state.ndim != 2 or state.shape[1] != 23:
        raise ValueError('Expected 22 robot measurements followed by one release-history bit')
    return dict(obs, state=state[:, :22])


def with_release_roles(parent):
    if getattr(parent, 'uses_release_history', False):
        return parent

    class TowerReleaseRolePolicy(with_target_roles(parent)):
        uses_release_history = True

        def __init__(self, *args, **kwargs):
            if len(args) > 3:
                args = (*args[:3], robot_observation(args[3]), *args[4:])
            else:
                kwargs['sample_obs'] = robot_observation(kwargs['sample_obs'])
            super().__init__(*args, **kwargs)
            self._recorded_handoff = None

        def _select_role_rows(self, private):
            if self._recorded_handoff is None or self._recorded_handoff.shape != private[:, 28].shape:
                raise RuntimeError('PPO row and stored release history do not match')
            return self._recorded_handoff

        def get_action(self, x, private_state, deterministic=False, alpha=0.0):
            obs = robot_observation(x)
            previous = self._recorded_handoff
            self._recorded_handoff = x['state'][:, 22].detach() > .5
            try:
                return super().get_action(obs, private_state, deterministic=deterministic, alpha=alpha)
            finally:
                self._recorded_handoff = previous

        def get_action_and_value(self, x, action=None, x_next=None, done=None, private_obs=None,
                                 org_x=None, alpha=0.0, adv=None):
            obs = robot_observation(x)
            previous = self._recorded_handoff
            self._recorded_handoff = x['state'][:, 22].detach() > .5
            try:
                return super().get_action_and_value(obs, action=action, x_next=x_next, done=done,
                                                    private_obs=private_obs, org_x=org_x, alpha=alpha, adv=adv)
            finally:
                self._recorded_handoff = previous

        def get_features(self, x):
            return super().get_features(robot_observation(x))

        def get_value(self, x, private_state):
            return super().get_value(robot_observation(x), private_state)

    return TowerReleaseRolePolicy
