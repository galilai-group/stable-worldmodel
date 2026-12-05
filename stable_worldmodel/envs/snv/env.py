"""SnvEnv: the ``gym.make`` env of an ``swm/*`` id that runs on stable-envs."""

from __future__ import annotations

import gymnasium as gym
import numpy as np


def _info_value(value):
    """An info value as the SWM envs gave it: a Python scalar for a 0-d
    number, a string, or an array."""
    if isinstance(value, str | np.str_):
        return value
    if not isinstance(value, np.ndarray | np.generic):
        return value
    if value.ndim:
        return value.copy()
    return value.item()


def _set_values(space, values: dict, row: int) -> None:
    """Set the value of each leaf of an SWM space to env ``row``."""
    for name, value in values.items():
        node = space
        for part in name.split('.'):
            node = node[part]
        value = np.asarray(value[row])
        value = int(value) if hasattr(node, 'n') else value.astype(node.dtype)
        node._value = value


class SnvEnv(gym.Env):
    """One env of a ``swm/*`` id that runs on stable-envs.

    ``gym.make`` returns it for the ids in
    :data:`stable_worldmodel.envs.snv.RECORDS`. It is a pool of one env, so
    it steps as ``World`` does. ``env.unwrapped.<name>`` reads
    ``state[0].<name>`` of the pool, and ``variation_space`` holds the
    variation of the env after each reset. The info has the keys of the
    SWM env's info; the ``variation.*`` columns are ``World`` columns only.

    Args:
        env_name: ``swm/*`` id with a record.
        render_mode: Only ``'rgb_array'``.
        **kwargs: SWM constructor arguments of the id.
    """

    metadata = {'render_modes': ['rgb_array'], 'render_fps': 10}

    def __init__(
        self, env_name: str, render_mode: str = 'rgb_array', **kwargs
    ):
        from stable_worldmodel.world.snv_pool import SnvPool

        self._pool = SnvPool(
            env_name, num_envs=1, render_mode=render_mode, **kwargs
        )
        self.render_mode = render_mode
        self.action_space = self._pool.single_action_space
        self.observation_space = self._pool.single_observation_space

    @property
    def variation_space(self):
        """SWM variation space of the env."""
        return self._pool.variation_space

    @property
    def state(self):
        """State router of the pool; ``state[0]`` is this env."""
        return self._pool.state

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        _, infos = self._pool.reset(seed=seed, options=options)
        _set_values(self.variation_space, self._pool.variation_values(), 0)
        return self._observation(infos), self._info(infos, 'reset')

    def step(self, action):
        _, _, terminated, truncated, infos = self._pool.step(
            np.asarray(action)[None]
        )
        return (
            self._observation(infos),
            float(infos['reward'][0, 0]),
            bool(terminated[0]),
            bool(truncated[0]),
            self._info(infos, 'step'),
        )

    def render(self):
        frame = self._pool.frames([0])
        size = self._pool.frame_size
        shape = (size, size) if isinstance(size, int) else tuple(size)
        if tuple(frame.shape[1:3]) != shape:
            from torchvision.transforms.v2.functional import resize

            chw = frame.permute(0, 3, 1, 2)
            frame = resize(chw, list(shape), antialias=True)
            frame = frame.permute(0, 2, 3, 1)
        return frame[0].cpu().numpy()

    def close(self):
        self._pool.close()

    def __getattr__(self, name: str):
        if name.startswith('_'):
            raise AttributeError(name)
        return getattr(self._pool.state[0], name)

    def _observation(self, infos):
        names = self._pool.record.observation
        if names == ('observation',):
            return infos['observation'][0, 0].copy()
        return {k: infos[k][0, 0].copy() for k in names}

    def _info(self, infos, phase: str) -> dict:
        observation = self._pool.record.observation
        keys = [k for k in self._pool.columns if k not in observation]
        if 'goal' in infos:
            keys.append('goal')
        info = {k: _info_value(infos[k][0][0]) for k in keys}
        if self._pool.env_name is not None:
            info['env_name'] = self._pool.env_name
        return self._pool.adapter.gym_info(info, phase)


__all__ = ['SnvEnv']
