"""The classic-control ids on stable-envs' Gymnasium classic-control classes.

``swm/CartPoleControl-v1``, ``swm/MountainCarControl-v0``,
``swm/MountainCarContinuousControl-v0``, ``swm/AcrobotControl-v1`` and
``swm/PendulumControl-v1``. stable-envs follows Gymnasium for the dynamics,
rewards, time limits and frames.
"""

from __future__ import annotations

from dataclasses import replace

import gymnasium as gym
import numpy as np
import torch

from stable_worldmodel.envs.snv.core import (
    Adapter,
    Config,
    Leaf,
    Native,
    Record,
    SwmHeld,
    VariationMap,
    per_row,
)


def _columns(s, *names):
    return torch.cat([s[n].reshape(-1, 1).double() for n in names], dim=1)


def _cartpole_obs(s):
    return _columns(s, 'x', 'x_dot', 'theta', 'theta_dot').float()


def _pendulum_obs(s):
    theta, speed = _columns(s, 'theta', 'theta_dot').unbind(1)
    return torch.stack([theta.cos(), theta.sin(), speed], 1).float()


def _acrobot_obs(s):
    t1, t2, d1, d2 = _columns(s, 'theta1', 'theta2', 'dtheta1', 'dtheta2').T
    return torch.stack(
        [t1.cos(), t1.sin(), t2.cos(), t2.sin(), d1, d2], 1
    ).float()


def _mountain_car_obs(s):
    return _columns(s, 'position', 'velocity').float()


def _cartpole_state(obs):
    return dict(zip(('x', 'x_dot', 'theta', 'theta_dot'), obs.T, strict=True))


def _pendulum_state(obs):
    return {
        'theta': np.arctan2(obs[:, 1], obs[:, 0]),
        'theta_dot': obs[:, 2],
    }


def _acrobot_state(obs):
    return {
        'theta1': np.arctan2(obs[:, 1], obs[:, 0]),
        'theta2': np.arctan2(obs[:, 3], obs[:, 2]),
        'dtheta1': obs[:, 4],
        'dtheta2': obs[:, 5],
    }


def _mountain_car_state(obs):
    return {'position': obs[:, 0], 'velocity': obs[:, 1]}


_STATE = {
    'CartPole': _cartpole_state,
    'Pendulum': _pendulum_state,
    'Acrobot': _acrobot_state,
    'MountainCar': _mountain_car_state,
    'MountainCarContinuous': _mountain_car_state,
}

_ENV_IDS = {
    'CartPole': {'CartPole-v1': {}, 'CartPole-v0': {'max_episode_steps': 200}},
    'Pendulum': {'Pendulum-v1': {}},
    'Acrobot': {'Acrobot-v1': {}},
    'MountainCar': {'MountainCar-v0': {}},
    'MountainCarContinuous': {'MountainCarContinuous-v0': {}},
}
"""Values of the SWM ``env_id`` argument, with the stable-envs arguments
that give each Gymnasium id."""


def _u8(value):
    """uint8 RGB of SWM RGB floats in [0, 1], as the SWM colour swap."""
    value = np.clip(np.asarray(value, np.float32), 0.0, 1.0)
    return (value * 255.0 + 0.5).astype(np.uint8)


def _color(paths, low, high, default) -> Leaf:
    space = _rgb_space(low, high, default)
    return Leaf(space=space, path=paths, to_snv=_u8)


def _rgb_space(low, high, default):
    from stable_worldmodel import spaces as swm_spaces

    return swm_spaces.Box(
        low=low,
        high=high,
        shape=(3,),
        dtype=np.float32,
        init_value=np.asarray(default, np.float32),
    )


def _rgb(*values):
    return tuple(v / 255 for v in values)


_BG = (('background.color',), 0.6, 1.0, (1.0, 1.0, 1.0))
_BLACK = (0.0, 0.0, 0.0)

_COLORS = {
    'CartPole': {
        'visuals.bg': _BG,
        'visuals.cart': (('cart.color', 'track.color'), 0.0, 0.4, _BLACK),
        'visuals.pole': (('pole.color',), 0.0, 1.0, _rgb(202, 152, 101)),
        'visuals.axle': (('axle.color',), 0.0, 1.0, _rgb(129, 132, 203)),
    },
    'MountainCar': {
        'visuals.bg': _BG,
        'visuals.fg': (
            ('car.color', 'terrain.color', 'flag.pole_color'),
            0.0,
            0.4,
            _BLACK,
        ),
    },
    'Acrobot': {
        'visuals.bg': _BG,
        'visuals.line': (('ground.color',), 0.0, 0.4, _BLACK),
        'visuals.link': (('link.color',), 0.0, 1.0, _rgb(0, 204, 204)),
        'visuals.joint': (('joint.color',), 0.0, 1.0, _rgb(204, 204, 0)),
    },
    'Pendulum': {
        'visuals.bg': _BG,
        'visuals.rod': (('rod.color',), 0.0, 1.0, _rgb(204, 77, 77)),
        'visuals.hub': (('axle.color', 'arrow.color'), 0.0, 0.4, _BLACK),
    },
}
_COLORS['MountainCarContinuous'] = _COLORS['MountainCar']
"""SWM colour leaves: ``{leaf: (stable-envs colour leaves, low, high,
default)}``. A leaf sets the parts of the scene that had its colour in the
Gymnasium frame, which the SWM env swapped after drawing."""


class _ExactPhysics(VariationMap):
    """The leaves of ``inner``; ``physics.*`` values that ``variation_values``
    gives reach stable-envs as float64.

    The SWM envs set the Gymnasium attribute to the given Python float, and
    stable-envs keeps a float64 value as it is, so a value such as
    ``{'physics.g': [9.81]}`` gives the trajectory of the SWM env.
    """

    def __init__(self, inner: VariationMap):
        super().__init__(default=inner.default)
        self.inner = inner

    def expand_spec(self, env):
        return self.inner.expand_spec(env)

    def options(self, options, rows, seeds, given):
        out, pending = super().options(options, rows, seeds, given)
        given_values = options.get('variation_values') or {}
        snv_values = out.get('variation_values', {})
        for name, value in given_values.items():
            if name.startswith('physics.') and name in snv_values:
                shape = np.shape(snv_values[name])
                snv_values[name] = np.asarray(value, np.float64).reshape(shape)
        return out, pending


class ClassicAdapter(Adapter):
    """SWM classic-control settings on stable-envs.

    ``env_id`` picks the Gymnasium id (``'CartPole-v0'`` gives a time limit
    of 200 steps) and the ``env_name`` column; another value raises
    ``ValueError``. ``sutton_barto_reward``, ``g`` and ``goal_velocity`` go
    to the stable-envs constructor, which applies them as Gymnasium does;
    ``g`` sets the default of ``physics.g``.

    The variation has the stable-envs ``physics.*`` leaves and the SWM
    ``visuals.*`` colour leaves, which SWM draws and passes to the
    stable-envs colour leaves as uint8 at each reset.

    The ``state`` reset option starts each reset env at a ``state`` column
    value (the Gymnasium observation): one value for every env or one per
    env. Pendulum and Acrobot angles come from their cosine and sine.
    ``low`` and ``high`` go to the Gymnasium reset, as before. stable-envs
    takes no Pendulum ``x_init`` or ``y_init``; they raise
    ``NotImplementedError``.
    """

    def make_variation(self) -> VariationMap:
        colors = {
            name: _color(*spec)
            for name, spec in _COLORS[self.record.cls].items()
        }
        return _ExactPhysics(
            Native(groups=('physics',), default=()) | SwmHeld(colors)
        )

    def configure(self, kwargs) -> Config:
        kwargs = dict(kwargs)
        env_id = kwargs.pop('env_id', self.record.env_name)
        choices = _ENV_IDS[self.record.cls]
        if env_id not in choices:
            raise ValueError(
                f'{self.record.cls} on stable-envs takes env_id in '
                f'{sorted(choices)}, got {env_id!r}'
            )
        config = super().configure({**choices[env_id], **kwargs})
        if env_id == self.record.env_name:
            return config
        return replace(config, record=replace(config.record, env_name=env_id))

    def reset_options(self, options, rows):
        options = dict(options)
        options.pop('state', None)
        unsupported = sorted({'x_init', 'y_init'} & set(options))
        if unsupported:
            raise NotImplementedError(
                f'{self.record.cls} on stable-envs takes no {unsupported} '
                'reset options'
            )
        return options

    def after_reset(self, state, options, rows):
        if 'state' not in options:
            return state
        import stable_envs as snv

        shape = self.record.observation_space.shape
        obs = per_row(options['state'], rows, shape, np.float64)
        state = state.clone()
        for name, value in _STATE[self.record.cls](obs).items():
            field = snv.get_field(state, name)
            value = torch.as_tensor(value, dtype=field.dtype)
            snv.set_field(state, name, value.reshape(field.shape))
        return state

    def columns(self, state, out, source, rows):
        if out is None:
            return super().columns(state, out, source, rows)
        return {'observation': out['observation'], 'state': out['observation']}

    def dataset_options(self, init_row, goal_row):
        """Start at the row's ``state``, with the row's variation leaves
        when the dataset has their columns."""
        options = {'state': np.asarray(init_row['state'], np.float64)}
        values = {
            name: np.asarray(init_row[f'variation.{name}'])
            for name in self.variation.names()
            if f'variation.{name}' in init_row
        }
        if values:
            options['variation_values'] = values
        return options


def _box(high, low=None):
    high = np.asarray(high, dtype=np.float32)
    low = -high if low is None else np.asarray(low, dtype=np.float32)
    return gym.spaces.Box(low=low, high=high, dtype=np.float32)


def _classic(cls, env_name, observation_space, observe, render_size):
    return Record(
        cls=cls,
        env_name=env_name,
        observation_space=observation_space,
        observation=('observation',),
        info=('state',),
        names={'observation': observe, 'state': 'observation'},
        render_size=render_size,
        adapter=ClassicAdapter,
    )


_THETA = 12 * 2 * np.pi / 360
_MOUNTAIN_CAR_SPACE = _box([0.6, 0.07], [-1.2, -0.07])

RECORDS = {
    'swm/CartPoleControl-v1': _classic(
        'CartPole',
        'CartPole-v1',
        _box([4.8, np.inf, _THETA * 2, np.inf]),
        _cartpole_obs,
        (400, 600),
    ),
    'swm/MountainCarControl-v0': _classic(
        'MountainCar',
        'MountainCar-v0',
        _MOUNTAIN_CAR_SPACE,
        _mountain_car_obs,
        (400, 600),
    ),
    'swm/MountainCarContinuousControl-v0': _classic(
        'MountainCarContinuous',
        'MountainCarContinuous-v0',
        _MOUNTAIN_CAR_SPACE,
        _mountain_car_obs,
        (400, 600),
    ),
    'swm/AcrobotControl-v1': _classic(
        'Acrobot',
        'Acrobot-v1',
        _box([1, 1, 1, 1, 4 * np.pi, 9 * np.pi]),
        _acrobot_obs,
        500,
    ),
    'swm/PendulumControl-v1': _classic(
        'Pendulum',
        'Pendulum-v1',
        _box([1.0, 1.0, 8.0]),
        _pendulum_obs,
        500,
    ),
}

__all__ = ['RECORDS', 'ClassicAdapter']
