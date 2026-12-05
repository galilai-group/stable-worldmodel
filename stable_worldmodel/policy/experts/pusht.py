import numpy as np

from stable_worldmodel.policy import BasePolicy


class PushTWeakPolicy(BasePolicy):
    """Collection policy for PushT: random actions near the block.

    Each action moves the agent target by a random offset, clipped to a
    square around the block so that the agent often touches it.

    Args:
        dist_constraint: Half-width in pixels of the square around the
            block that the agent target stays in.
        seed: Seed of the action sampler.
        **kwargs: Arbitrary keyword arguments passed to ``BasePolicy``.
    """

    def __init__(self, dist_constraint=100, seed: int | None = None, **kwargs):
        super().__init__(**kwargs)
        self.dist_constraint = dist_constraint
        self.discrete = False
        assert self.dist_constraint > 0, 'dist_constraint must be positive.'
        self.set_seed(seed)

    def set_seed(self, seed: int | None) -> None:
        """Set the random seed for action sampling.

        Args:
            seed: The seed value.
        """
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def set_env(self, env):
        self.env = env
        spec = getattr(self.env, 'spec', None)
        if spec is None:
            envs = getattr(self.env, 'envs', None)
            if envs and len(envs) > 0:
                spec = envs[0].spec
        assert spec is not None and 'swm/PushT' in spec.id, (
            'PushTWeakPolicy can only be used with the PushT environment.'
        )
        self.discrete = 'Discrete' in spec.id

    def get_action(self, info_dict, **kwargs):
        assert hasattr(self, 'env'), 'Environment not set for the policy'
        agent, block, scale, quantizers = self._positions()
        noise = self.rng.uniform(-1, 1, size=agent.shape)
        target = np.clip(
            agent + noise * scale,
            block - self.dist_constraint,
            block + self.dist_constraint,
        )
        action = np.clip((target - agent) / scale, -1, 1)
        actions = np.zeros(self.env.action_space.shape, dtype=np.float32)
        for i in range(len(agent)):
            actions[i] = (
                quantizers[i].quantize(action[i])
                if self.discrete
                else action[i]
            )
        return actions

    def _positions(self):
        """Agent and block positions ``(n, 2)``, action scale and the
        quantizer of each env (None for continuous actions)."""
        from stable_worldmodel.world.snv_pool import SnvPool

        if isinstance(self.env, SnvPool):
            s = self.state
            agent = s.agent.position.cpu().numpy().astype(np.float64)
            block = s.block.position.cpu().numpy().astype(np.float64)
            quantizer = s.quantizer if self.discrete else None
            return agent, block, s.action_scale, [quantizer] * len(agent)
        if hasattr(self.env, 'envs'):
            envs = [e.unwrapped for e in self.env.envs]
        else:
            base_env = self.env.unwrapped
            if hasattr(base_env, 'envs'):
                envs = [e.unwrapped for e in base_env.envs]
            else:
                envs = [base_env]
        agent = np.array([tuple(e.agent.position) for e in envs], np.float64)
        block = np.array([tuple(e.block.position) for e in envs], np.float64)
        quantizers = [e.quantizer if self.discrete else None for e in envs]
        return agent, block, envs[0].action_scale, quantizers
