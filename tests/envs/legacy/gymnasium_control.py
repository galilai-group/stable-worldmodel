"""SWM classic-control wrappers before stable-envs, kept as references."""

import gymnasium as gym
import numpy as np

from stable_worldmodel import spaces as swm_spaces


class GymControlWrapper(gym.Wrapper):
    """Base wrapper for Gymnasium classic-control envs with variation_space.

    Subclasses must set:
      - ``variation_space`` (swm_spaces.Dict) in ``__init__``.
      - ``DEFAULT_VARIATIONS`` (tuple of dotted keys) as a class attribute.
      - ``_apply_physical_variations(active)``: write the sampled values onto
        ``self.env.unwrapped``.
    """

    DEFAULT_VARIATIONS: tuple = ()
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 30}

    def __init__(self, env_id, render_mode=None, **kwargs):
        env = gym.make(env_id, render_mode=render_mode, **kwargs)
        super().__init__(env)
        self.env_name = env_id
        self.variation_space = None

    def reset(self, seed=None, options=None):
        options = options or {}

        assert self.variation_space is not None, (
            'variation_space must be set by subclass before reset'
        )
        swm_spaces.reset_variation_space(
            self.variation_space,
            seed=seed,
            options=options,
            default_variations=self.DEFAULT_VARIATIONS,
        )

        sampled_keys = options.get('variation', self.DEFAULT_VARIATIONS)
        explicit_keys = list(options.get('variation_values', {}).keys())
        active = list(sampled_keys) + explicit_keys

        self._apply_physical_variations(active)

        obs, info = super().reset(seed=seed, options=options)
        info['env_name'] = self.env_name
        info['state'] = np.asarray(obs, dtype=np.float32)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info['env_name'] = self.env_name
        info['state'] = np.asarray(obs, dtype=np.float32)
        return obs, reward, terminated, truncated, info

    def _apply_physical_variations(self, active):
        raise NotImplementedError

    def _color_swaps(self):
        """Return a list of ``(src_rgb_tuple, target_value_array)`` pairs.

        ``src_rgb_tuple`` is a uint8 RGB triple matching pixels emitted by the
        underlying env's ``render()`` (e.g. ``(0, 0, 0)`` for CartPole's cart).
        ``target_value_array`` is a length-3 array in ``[0, 1]`` from the
        variation_space. Override per-env; default is no-op.
        """
        return []

    def render(self):
        img = self.env.render()
        if img is None or not isinstance(img, np.ndarray) or img.ndim != 3:
            return img
        swaps = self._color_swaps()
        if not swaps:
            return img
        img = img.copy()
        for src, tgt in swaps:
            src_arr = np.asarray(src, dtype=np.uint8)
            tgt_arr = np.clip(np.asarray(tgt, dtype=np.float32), 0.0, 1.0)
            tgt_u8 = (tgt_arr * 255.0 + 0.5).astype(np.uint8)
            if np.array_equal(src_arr, tgt_u8):
                continue
            mask = (img[..., :3] == src_arr).all(axis=-1)
            img[mask, :3] = tgt_u8
        return img


class CartPoleWrapper(GymControlWrapper):
    DEFAULT_VARIATIONS = ()

    def __init__(self, env_id='CartPole-v1', render_mode=None, **kwargs):
        super().__init__(env_id, render_mode=render_mode, **kwargs)
        self.variation_space = swm_spaces.Dict(
            {
                'physics': swm_spaces.Dict(
                    {
                        'gravity': swm_spaces.Box(
                            low=4.9,
                            high=14.7,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([9.8], dtype=np.float32),
                        ),
                        'masscart': swm_spaces.Box(
                            low=0.5,
                            high=1.5,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([1.0], dtype=np.float32),
                        ),
                        'masspole': swm_spaces.Box(
                            low=0.05,
                            high=0.5,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([0.1], dtype=np.float32),
                        ),
                        'length': swm_spaces.Box(
                            low=0.25,
                            high=0.75,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([0.5], dtype=np.float32),
                        ),
                        'force_mag': swm_spaces.Box(
                            low=5.0,
                            high=15.0,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([10.0], dtype=np.float32),
                        ),
                        'tau': swm_spaces.Box(
                            low=0.01,
                            high=0.04,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([0.02], dtype=np.float32),
                        ),
                    }
                ),
                'visuals': swm_spaces.Dict(
                    {
                        'bg': swm_spaces.Box(
                            low=0.6,
                            high=1.0,
                            shape=(3,),
                            dtype=np.float32,
                            init_value=np.array(
                                [1.0, 1.0, 1.0], dtype=np.float32
                            ),
                        ),
                        'cart': swm_spaces.Box(
                            low=0.0,
                            high=0.4,
                            shape=(3,),
                            dtype=np.float32,
                            init_value=np.array(
                                [0.0, 0.0, 0.0], dtype=np.float32
                            ),
                        ),
                        'pole': swm_spaces.Box(
                            low=0.0,
                            high=1.0,
                            shape=(3,),
                            dtype=np.float32,
                            init_value=np.array(
                                [202 / 255, 152 / 255, 101 / 255],
                                dtype=np.float32,
                            ),
                        ),
                        'axle': swm_spaces.Box(
                            low=0.0,
                            high=1.0,
                            shape=(3,),
                            dtype=np.float32,
                            init_value=np.array(
                                [129 / 255, 132 / 255, 203 / 255],
                                dtype=np.float32,
                            ),
                        ),
                    }
                ),
            }
        )

    def _apply_physical_variations(self, active):
        env = self.env.unwrapped
        phys = self.variation_space['physics']
        env.gravity = float(phys['gravity'].value[0])
        env.masscart = float(phys['masscart'].value[0])
        env.masspole = float(phys['masspole'].value[0])
        env.length = float(phys['length'].value[0])
        env.force_mag = float(phys['force_mag'].value[0])
        env.tau = float(phys['tau'].value[0])
        env.total_mass = env.masspole + env.masscart
        env.polemass_length = env.masspole * env.length

    def _color_swaps(self):
        v = self.variation_space['visuals']
        return [
            ((255, 255, 255), v['bg'].value),
            ((0, 0, 0), v['cart'].value),
            ((202, 152, 101), v['pole'].value),
            ((129, 132, 203), v['axle'].value),
        ]


def _mc_visuals_space():
    return swm_spaces.Dict(
        {
            'bg': swm_spaces.Box(
                low=0.6,
                high=1.0,
                shape=(3,),
                dtype=np.float32,
                init_value=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            ),
            'fg': swm_spaces.Box(
                low=0.0,
                high=0.4,
                shape=(3,),
                dtype=np.float32,
                init_value=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            ),
        }
    )


class MountainCarWrapper(GymControlWrapper):
    DEFAULT_VARIATIONS = ()

    def __init__(self, env_id='MountainCar-v0', render_mode=None, **kwargs):
        super().__init__(env_id, render_mode=render_mode, **kwargs)
        self.variation_space = swm_spaces.Dict(
            {
                'physics': swm_spaces.Dict(
                    {
                        'gravity': swm_spaces.Box(
                            low=0.00125,
                            high=0.00375,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([0.0025], dtype=np.float32),
                        ),
                        'force': swm_spaces.Box(
                            low=0.0005,
                            high=0.0015,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([0.001], dtype=np.float32),
                        ),
                        'max_speed': swm_spaces.Box(
                            low=0.035,
                            high=0.105,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([0.07], dtype=np.float32),
                        ),
                    }
                ),
                'visuals': _mc_visuals_space(),
            }
        )

    def _apply_physical_variations(self, active):
        env = self.env.unwrapped
        phys = self.variation_space['physics']
        env.gravity = float(phys['gravity'].value[0])
        env.force = float(phys['force'].value[0])
        env.max_speed = float(phys['max_speed'].value[0])

    def _color_swaps(self):
        v = self.variation_space['visuals']
        return [
            ((255, 255, 255), v['bg'].value),
            ((0, 0, 0), v['fg'].value),
        ]


class MountainCarContinuousWrapper(GymControlWrapper):
    """Continuous MountainCar.

    Note: gravity is hardcoded (0.0025) inside the env's ``step`` and not exposed
    as an attribute, so it cannot be varied without monkey-patching the step fn.
    """

    DEFAULT_VARIATIONS = ()

    def __init__(
        self, env_id='MountainCarContinuous-v0', render_mode=None, **kwargs
    ):
        super().__init__(env_id, render_mode=render_mode, **kwargs)
        self.variation_space = swm_spaces.Dict(
            {
                'physics': swm_spaces.Dict(
                    {
                        'power': swm_spaces.Box(
                            low=0.00075,
                            high=0.00225,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([0.0015], dtype=np.float32),
                        ),
                        'max_speed': swm_spaces.Box(
                            low=0.035,
                            high=0.105,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([0.07], dtype=np.float32),
                        ),
                    }
                ),
                'visuals': _mc_visuals_space(),
            }
        )

    def _apply_physical_variations(self, active):
        env = self.env.unwrapped
        phys = self.variation_space['physics']
        env.power = float(phys['power'].value[0])
        env.max_speed = float(phys['max_speed'].value[0])

    def _color_swaps(self):
        v = self.variation_space['visuals']
        return [
            ((255, 255, 255), v['bg'].value),
            ((0, 0, 0), v['fg'].value),
        ]


class AcrobotWrapper(GymControlWrapper):
    DEFAULT_VARIATIONS = ()

    def __init__(self, env_id='Acrobot-v1', render_mode=None, **kwargs):
        super().__init__(env_id, render_mode=render_mode, **kwargs)
        self.variation_space = swm_spaces.Dict(
            {
                'physics': swm_spaces.Dict(
                    {
                        'link_length_1': swm_spaces.Box(
                            low=0.5,
                            high=1.5,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([1.0], dtype=np.float32),
                        ),
                        'link_length_2': swm_spaces.Box(
                            low=0.5,
                            high=1.5,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([1.0], dtype=np.float32),
                        ),
                        'link_mass_1': swm_spaces.Box(
                            low=0.5,
                            high=1.5,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([1.0], dtype=np.float32),
                        ),
                        'link_mass_2': swm_spaces.Box(
                            low=0.5,
                            high=1.5,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([1.0], dtype=np.float32),
                        ),
                        'link_com_pos_1': swm_spaces.Box(
                            low=0.25,
                            high=0.75,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([0.5], dtype=np.float32),
                        ),
                        'link_com_pos_2': swm_spaces.Box(
                            low=0.25,
                            high=0.75,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([0.5], dtype=np.float32),
                        ),
                        'link_moi': swm_spaces.Box(
                            low=0.5,
                            high=1.5,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([1.0], dtype=np.float32),
                        ),
                    }
                ),
                'visuals': swm_spaces.Dict(
                    {
                        'bg': swm_spaces.Box(
                            low=0.6,
                            high=1.0,
                            shape=(3,),
                            dtype=np.float32,
                            init_value=np.array(
                                [1.0, 1.0, 1.0], dtype=np.float32
                            ),
                        ),
                        'line': swm_spaces.Box(
                            low=0.0,
                            high=0.4,
                            shape=(3,),
                            dtype=np.float32,
                            init_value=np.array(
                                [0.0, 0.0, 0.0], dtype=np.float32
                            ),
                        ),
                        'link': swm_spaces.Box(
                            low=0.0,
                            high=1.0,
                            shape=(3,),
                            dtype=np.float32,
                            init_value=np.array(
                                [0.0, 204 / 255, 204 / 255],
                                dtype=np.float32,
                            ),
                        ),
                        'joint': swm_spaces.Box(
                            low=0.0,
                            high=1.0,
                            shape=(3,),
                            dtype=np.float32,
                            init_value=np.array(
                                [204 / 255, 204 / 255, 0.0],
                                dtype=np.float32,
                            ),
                        ),
                    }
                ),
            }
        )

    def _apply_physical_variations(self, active):
        env = self.env.unwrapped
        phys = self.variation_space['physics']
        env.LINK_LENGTH_1 = float(phys['link_length_1'].value[0])
        env.LINK_LENGTH_2 = float(phys['link_length_2'].value[0])
        env.LINK_MASS_1 = float(phys['link_mass_1'].value[0])
        env.LINK_MASS_2 = float(phys['link_mass_2'].value[0])
        env.LINK_COM_POS_1 = float(phys['link_com_pos_1'].value[0])
        env.LINK_COM_POS_2 = float(phys['link_com_pos_2'].value[0])
        env.LINK_MOI = float(phys['link_moi'].value[0])

    def _color_swaps(self):
        v = self.variation_space['visuals']
        return [
            ((255, 255, 255), v['bg'].value),
            ((0, 204, 204), v['link'].value),
            ((204, 204, 0), v['joint'].value),
            ((0, 0, 0), v['line'].value),
        ]


class PendulumWrapper(GymControlWrapper):
    DEFAULT_VARIATIONS = ()

    def __init__(self, env_id='Pendulum-v1', render_mode=None, **kwargs):
        super().__init__(env_id, render_mode=render_mode, **kwargs)
        self.variation_space = swm_spaces.Dict(
            {
                'physics': swm_spaces.Dict(
                    {
                        'g': swm_spaces.Box(
                            low=5.0,
                            high=15.0,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([10.0], dtype=np.float32),
                        ),
                        'm': swm_spaces.Box(
                            low=0.5,
                            high=1.5,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([1.0], dtype=np.float32),
                        ),
                        'l': swm_spaces.Box(
                            low=0.5,
                            high=1.5,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([1.0], dtype=np.float32),
                        ),
                        'max_torque': swm_spaces.Box(
                            low=1.0,
                            high=4.0,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([2.0], dtype=np.float32),
                        ),
                        'max_speed': swm_spaces.Box(
                            low=4.0,
                            high=12.0,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([8.0], dtype=np.float32),
                        ),
                        'dt': swm_spaces.Box(
                            low=0.025,
                            high=0.1,
                            shape=(1,),
                            dtype=np.float32,
                            init_value=np.array([0.05], dtype=np.float32),
                        ),
                    }
                ),
                'visuals': swm_spaces.Dict(
                    {
                        'bg': swm_spaces.Box(
                            low=0.6,
                            high=1.0,
                            shape=(3,),
                            dtype=np.float32,
                            init_value=np.array(
                                [1.0, 1.0, 1.0], dtype=np.float32
                            ),
                        ),
                        'rod': swm_spaces.Box(
                            low=0.0,
                            high=1.0,
                            shape=(3,),
                            dtype=np.float32,
                            init_value=np.array(
                                [204 / 255, 77 / 255, 77 / 255],
                                dtype=np.float32,
                            ),
                        ),
                        'hub': swm_spaces.Box(
                            low=0.0,
                            high=0.4,
                            shape=(3,),
                            dtype=np.float32,
                            init_value=np.array(
                                [0.0, 0.0, 0.0], dtype=np.float32
                            ),
                        ),
                    }
                ),
            }
        )

    def _apply_physical_variations(self, active):
        env = self.env.unwrapped
        phys = self.variation_space['physics']
        env.g = float(phys['g'].value[0])
        env.m = float(phys['m'].value[0])
        env.l = float(phys['l'].value[0])
        env.max_torque = float(phys['max_torque'].value[0])
        env.max_speed = float(phys['max_speed'].value[0])
        env.dt = float(phys['dt'].value[0])

    def _color_swaps(self):
        v = self.variation_space['visuals']
        return [
            ((255, 255, 255), v['bg'].value),
            ((204, 77, 77), v['rod'].value),
            ((0, 0, 0), v['hub'].value),
        ]
