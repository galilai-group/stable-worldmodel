"""SnvEnv: the ``gym.make`` env of an ``swm/*`` id that runs on stable-envs."""

from __future__ import annotations

import sys
import warnings
from collections.abc import Sequence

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
        shape = self._pool.frame_shape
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
        adapter = self._pool.adapter
        if name in adapter.exposed:
            return getattr(adapter, name)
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
        return self._pool.adapter.gym_info(info, phase, self._pool.source_info)


def deprecated_module(module: str, use: str) -> None:
    """Warn that the module ``module`` is deprecated; ``use`` says what to
    use instead. Call it at the top level of the module."""
    warnings.warn(
        f'{module} is deprecated; {use}', DeprecationWarning, stacklevel=3
    )


def deprecated_env(
    swm_id: str, name: str, params: Sequence[str] = ()
) -> type[SnvEnv]:
    """A deprecated env class that makes the stable-envs env of ``swm_id``.

    The class takes the arguments of the old class ``name``: ``params``
    are the names of its positional arguments, in order, and keyword
    arguments pass as they are. ``render_mode`` None is ``'rgb_array'``.
    Each instance warns with a ``DeprecationWarning``.

    Args:
        swm_id: ``swm/*`` id with a record.
        name: Name of the old class.
        params: Names of the old positional arguments, in order.
    """
    params = tuple(params)

    def __init__(self, *args, **kwargs):
        if len(args) > len(params):
            raise TypeError(
                f'{name}() takes at most {len(params)} positional '
                f'arguments ({len(args)} given)'
            )
        for key, value in zip(params, args, strict=False):
            if key in kwargs:
                raise TypeError(f'{name}() got two values for {key!r}')
            kwargs[key] = value
        warnings.warn(
            f'{name} is deprecated; use gym.make({swm_id!r}) or '
            f'swm.World({swm_id!r}, ...)',
            DeprecationWarning,
            stacklevel=2,
        )
        render_mode = kwargs.pop('render_mode', None) or 'rgb_array'
        SnvEnv.__init__(self, swm_id, render_mode=render_mode, **kwargs)

    module = sys._getframe(1).f_globals.get('__name__', __name__)
    return type(
        name,
        (SnvEnv,),
        {
            '__init__': __init__,
            '__module__': module,
            '__doc__': f'Deprecated: the ``gym.make({swm_id!r})`` env, '
            f'with the arguments of the old ``{name}``.',
        },
    )


__all__ = ['SnvEnv', 'deprecated_env', 'deprecated_module']
