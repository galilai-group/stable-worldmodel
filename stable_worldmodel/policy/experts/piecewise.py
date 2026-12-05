import numpy as np

from stable_worldmodel.policy import BasePolicy


class PiecewiseExpert(BasePolicy):
    """Expert policy for Piecewise.

    It solves the motion equation ``next = pos + action * speed +
    bias[zone]`` for the action that moves the agent to the target, and
    clips it to ``[-1, 1]``.

    Args:
        action_noise: Standard deviation of Gaussian action noise.
        action_repeat_prob: Probability that an env repeats its last action.
        seed: Seed of the noise and repeat sampler.
        **kwargs: Arbitrary keyword arguments passed to ``BasePolicy``.
    """

    def __init__(
        self,
        action_noise: float = 0.0,
        action_repeat_prob: float = 0.0,
        seed: int | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.type = 'expert'
        self.action_noise = float(action_noise)
        self.action_repeat_prob = float(action_repeat_prob)
        self._last_action = None
        self.set_seed(seed)

    def set_seed(self, seed: int | None) -> None:
        """Set the random seed for action noise and repeats.

        Args:
            seed: The seed value.
        """
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def get_action(self, info_dict, **kwargs):
        s = self.state
        agent = s.agent.position.cpu().numpy().astype(np.float32)
        goal = s.target.position.cpu().numpy().astype(np.float32)
        speed = s.agent.speed.cpu().numpy().astype(np.float32).reshape(-1, 1)
        n = int(s.grid_n)
        border = s.BORDER_SIZE
        play = float(s.IMG_SIZE - 2 * border)
        cell = np.trunc((agent.astype(np.float64) - border) / play * n)
        cell = np.clip(cell, 0, n - 1).astype(np.int64)
        zone = cell[:, 1] * n + cell[:, 0]
        biases = np.stack(
            [
                s[f'zones.bias_{i}'].cpu().numpy().reshape(-1, 2)
                for i in range(n * n)
            ],
            axis=1,
        ).astype(np.float32)
        bias = biases[np.arange(len(agent)), zone]
        actions = (goal - agent - bias) / speed

        if self.action_noise > 0:
            actions = actions + self.rng.normal(
                0.0, self.action_noise, size=actions.shape
            ).astype(np.float32)
        if self._last_action is not None and self.action_repeat_prob > 0.0:
            repeat = (
                self.rng.uniform(0.0, 1.0, size=(len(actions),))
                < self.action_repeat_prob
            )
            actions[repeat] = self._last_action[repeat]
        actions = np.clip(actions, -1.0, 1.0).astype(np.float32)
        self._last_action = actions
        return actions.reshape(self.env.action_space.shape)
