import pickle

import numpy as np
from typing_extensions import deprecated

from stable_worldmodel.policy import BasePolicy


class SB3Normalizer:
    """Observation normalizer from Stable Baselines3 ``VecNormalize``
    statistics.

    Args:
        stats_path: Path to the pickled ``VecNormalize``.
        clip_obs: Bound of the normalized observation.
        epsilon: Added to the variance.
    """

    def __init__(
        self,
        stats_path: str,
        clip_obs: float = 10.0,
        epsilon: float = 1e-8,
    ):
        with open(stats_path, 'rb') as f:
            vec_normalize = pickle.load(f)

        self.mean = vec_normalize.obs_rms.mean
        self.var = vec_normalize.obs_rms.var
        self.epsilon = epsilon
        self.clip_obs = clip_obs

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.normalize(obs)

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        norm_obs = (obs - self.mean) / np.sqrt(self.var + self.epsilon)
        return np.clip(norm_obs, -self.clip_obs, self.clip_obs)


class DMCExpert(BasePolicy):
    """SAC expert of a DM Control id, trained with Stable Baselines3.

    It reads the observation of every env from ``policy.state``, or from
    ``info_dict['observation']`` for an env without a state.

    Args:
        ckpt_path: Path to the Stable Baselines3 ``.zip`` of the policy.
        vec_normalize_path: Path to the ``.pkl`` of the normalization
            statistics.
        noise_std: Standard deviation of Gaussian noise added to actions.
        seed: Seed of the action noise and of the model.
        device: Device of the model, for example ``'cpu'`` or ``'cuda'``.
        **kwargs: Arbitrary keyword arguments passed to ``BasePolicy``.
    """

    def __init__(
        self,
        ckpt_path: str,
        vec_normalize_path: str,
        noise_std: float = 0.0,
        seed: int | None = None,
        device: str = 'cpu',
        **kwargs,
    ):
        super().__init__(**kwargs)

        try:
            import stable_baselines3 as sb3
        except ImportError:
            raise ImportError(
                'stable_baselines3 is required to use DMCExpert. '
                "Please install it via 'uv add stable-baselines3'."
            )

        self.model = sb3.SAC.load(ckpt_path, device=device)
        self.normalizer = SB3Normalizer(vec_normalize_path)
        self.rng = np.random.default_rng(seed)
        self.noise_std = noise_std
        self.type = 'expert'

        if seed is not None:
            self.model.set_random_seed(seed)

    def get_action(self, info_dict, **kwargs):
        if hasattr(self.env, 'state'):
            obs = self.state.observation.detach().cpu().numpy()
        else:
            if 'observation' not in info_dict:
                raise KeyError('Observation key missing in info_dict')
            obs = np.asarray(info_dict['observation']).squeeze()
            if obs.ndim == 1:
                obs = obs[None, :]

        if obs.ndim != 2:
            raise ValueError(
                f'Expected observation shape (num_envs, obs_dim), got {obs.shape}'
            )

        normalized_obs = self.normalizer(obs)
        actions, _ = self.model.predict(normalized_obs, deterministic=False)
        if self.noise_std > 0:
            noise = self.rng.normal(0, self.noise_std, size=actions.shape)
            actions = actions + noise
        return np.clip(actions, -1.0, 1.0).astype(np.float32)


@deprecated('DMCExpertPolicy is deprecated; use DMCExpert')
class DMCExpertPolicy(DMCExpert):
    """Deprecated name of :class:`DMCExpert`."""
