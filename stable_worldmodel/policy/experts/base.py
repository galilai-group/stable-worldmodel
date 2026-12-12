import numpy as np

from stable_worldmodel.policy import BasePolicy


class SeededPolicy(BasePolicy):
    """A policy that samples from the NumPy generator ``rng``."""

    def set_seed(self, seed: int | None) -> None:
        """Make ``rng`` from ``seed``."""
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def _noisy(self, actions: np.ndarray, std: float) -> np.ndarray:
        """``actions`` plus float32 Gaussian noise of deviation ``std``."""
        if std > 0:
            noise = self.rng.normal(0.0, std, size=actions.shape)
            actions = actions + noise.astype(np.float32)
        return actions
