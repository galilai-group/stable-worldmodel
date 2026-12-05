"""``swm/PFRocketLanding-v0`` on stable-envs' ``PyFlytRocketLanding``."""

from __future__ import annotations

from dataclasses import replace

import gymnasium as gym
import numpy as np

from stable_worldmodel.envs.snv.core import Adapter, Config, Record

SIMULATOR_ARGS = (
    'sparse_reward',
    'ceiling',
    'max_displacement',
    'max_duration_seconds',
    'agent_hz',
)
"""SWM constructor arguments that go into stable-envs' ``simulator_config``."""


class RocketAdapter(Adapter):
    """SWM rocket landing settings on stable-envs.

    ``sparse_reward``, ``ceiling``, ``max_displacement``,
    ``max_duration_seconds`` and ``agent_hz`` go into stable-envs'
    ``simulator_config``, which applies them as PyFlyt does.
    ``render_resolution`` ``(n, n)`` sets the frame size. stable-envs has
    only the quaternion observation, so ``angle_representation`` must be
    ``'quaternion'``. The ``randomize_drop`` and ``accelerate_drop`` reset
    options pass to stable-envs as they are. The info columns are the keys
    of ``env.source_info``: the observation and the ``out_of_bounds``,
    ``fatal_collision`` and ``env_complete`` flags. stable-envs draws only
    a State of every env, so a partial reset draws its rows from the
    RenderState.
    """

    source_columns = True
    full_state_render = True

    def configure(self, kwargs) -> Config:
        kwargs = dict(kwargs)
        simulator = {k: kwargs.pop(k) for k in SIMULATOR_ARGS if k in kwargs}
        angles = kwargs.pop('angle_representation', 'quaternion')
        if angles != 'quaternion':
            raise ValueError(
                'PyFlytRocketLanding on stable-envs takes only '
                f"angle_representation='quaternion', got {angles!r}"
            )
        resolution = kwargs.pop('render_resolution', None)
        if simulator:
            kwargs['simulator_config'] = {
                **(kwargs.get('simulator_config') or {}),
                **simulator,
            }
        config = super().configure(kwargs)
        if resolution is None:
            return config
        height, width = (int(v) for v in resolution)
        if height != width:
            raise ValueError(
                'PyFlytRocketLanding on stable-envs draws square frames; '
                f'render_resolution must be (n, n), got {tuple(resolution)}'
            )
        return replace(
            config, record=replace(config.record, render_size=height)
        )


ROCKET = Record(
    cls='PyFlytRocketLanding',
    env_name=None,
    observation_space=gym.spaces.Box(
        low=np.array([-np.inf] * 29 + [0.0]),
        high=np.array([np.inf] * 29 + [1.0]),
        dtype=np.float64,
    ),
    observation=('observation',),
    names={'observation': 'current.wrapper.state'},
    goal=True,
    render_size=480,
    adapter=RocketAdapter,
)

RECORDS = {'swm/PFRocketLanding-v0': ROCKET}

__all__ = ['RECORDS', 'ROCKET', 'RocketAdapter', 'SIMULATOR_ARGS']
