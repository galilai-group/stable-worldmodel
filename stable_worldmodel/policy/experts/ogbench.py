import numpy as np

from stable_worldmodel.policy import BasePolicy


IDS = ('swm/OGBCube-v0', 'swm/OGBScene-v0')


class _OracleEnv:
    """The env attributes that OGBench's oracles read."""

    def __init__(self, arm_bounds, control_timestep):
        self._arm_sampling_bounds = arm_bounds
        self._control_timestep = control_timestep

    @property
    def unwrapped(self):
        return self

    def normalize_action(self, action):
        from stable_worldmodel.envs.snv.ogbench import normalize_action

        return normalize_action(action)


class OGBenchExpert(BasePolicy):
    """OGBench's data-collection oracles for ``swm/OGBCube-v0`` and
    ``swm/OGBScene-v0``.

    Use it with ``mode='data_collection'``. The oracles read the OGBench
    info columns of each env, as the pool gives them; the policy computes
    no other env info. The envs whose oracle finishes its subtask get new
    targets with one ``set_new_target`` call per step (in
    ``stable_worldmodel.envs.snv.ogbench``), and their oracles read the
    columns that it returns.

    Args:
        policy_type: ``'plan_oracle'`` (a non-Markovian oracle that follows
            a pre-computed plan) or ``'markov_oracle'`` (a closed-loop
            oracle with Gaussian action noise).
        action_noise: Action noise level of both policy types.
        p_random_action: Probability of a random action.
        noise_smoothing: Action noise smoothing of ``'plan_oracle'``.
        min_norm: Minimum action norm of ``'markov_oracle'``.
        seed: Seed of the noise sampler.
        **kwargs: Arbitrary keyword arguments passed to ``BasePolicy``.

    Note: see the OGBench parameters per env and policy type in
    https://github.com/seohongpark/ogbench/blob/master/data_gen_scripts/commands.sh
    """

    def __init__(
        self,
        policy_type='markov_oracle',
        action_noise=0.1,
        p_random_action=0.0,
        noise_smoothing=0.5,
        min_norm=0.4,
        seed: int | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if policy_type not in ('plan_oracle', 'markov_oracle'):
            raise ValueError(
                "policy_type must be 'plan_oracle' or 'markov_oracle', "
                f'got {policy_type!r}'
            )
        self.type = policy_type
        self.action_noise = action_noise
        self.p_random_action = p_random_action
        self.noise_smoothing = noise_smoothing
        self.min_norm = min_norm
        self.set_seed(seed)

    def set_seed(self, seed: int | None) -> None:
        """Set the random seed for action sampling.

        Args:
            seed: The seed value.
        """
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def set_env(self, env):
        from stable_worldmodel.envs.snv.ogbench import ARM_BOUNDS

        if getattr(getattr(env, 'spec', None), 'id', None) not in IDS:
            raise ValueError(
                'OGBenchExpert works only with swm/OGBCube-v0 and '
                'swm/OGBScene-v0'
            )
        self.env = env
        cell = 'Cube' if 'Cube' in env.spec.id else 'Scene'
        timestep = env.adapter.timestep
        self._oracle_env = _OracleEnv(ARM_BOUNDS[cell].copy(), timestep)
        self._oracle_agents = self._make_oracles(cell)
        self._xi = np.zeros(env.num_envs)
        self._agents = [None] * env.num_envs

    def _make_oracles(self, cell):
        from ogbench.manipspace.oracles.markov.button_markov import (
            ButtonMarkovOracle,
        )
        from ogbench.manipspace.oracles.markov.cube_markov import (
            CubeMarkovOracle,
        )
        from ogbench.manipspace.oracles.markov.drawer_markov import (
            DrawerMarkovOracle,
        )
        from ogbench.manipspace.oracles.markov.window_markov import (
            WindowMarkovOracle,
        )
        from ogbench.manipspace.oracles.plan.button_plan import (
            ButtonPlanOracle,
        )
        from ogbench.manipspace.oracles.plan.cube_plan import CubePlanOracle
        from ogbench.manipspace.oracles.plan.drawer_plan import (
            DrawerPlanOracle,
        )
        from ogbench.manipspace.oracles.plan.window_plan import (
            WindowPlanOracle,
        )

        env, n = self._oracle_env, self.env.num_envs
        if self.type == 'markov_oracle':
            cube = {'min_norm': self.min_norm}
            if cell == 'Scene':
                cube['max_step'] = 100
            classes = {
                'cube': (CubeMarkovOracle, cube),
                'button': (ButtonMarkovOracle, {'min_norm': self.min_norm}),
                'drawer': (DrawerMarkovOracle, {'min_norm': self.min_norm}),
                'window': (WindowMarkovOracle, {'min_norm': self.min_norm}),
            }
        else:
            plan = {
                'noise': self.action_noise,
                'noise_smoothing': self.noise_smoothing,
            }
            classes = {
                'cube': (CubePlanOracle, plan),
                'button': (ButtonPlanOracle, plan),
                'drawer': (DrawerPlanOracle, plan),
                'window': (WindowPlanOracle, plan),
            }
        tasks = ('cube',) if cell == 'Cube' else tuple(classes)
        return {
            task: [
                classes[task][0](env=env, **classes[task][1]) for _ in range(n)
            ]
            for task in tasks
        }

    def get_action(self, info_dict, **kwargs):
        from stable_worldmodel.envs.snv.ogbench import set_new_target

        if not hasattr(self, 'env'):
            raise RuntimeError('Environment not set for the policy')
        if 'privileged/target_task' not in info_dict:
            raise ValueError(
                "OGBenchExpert needs the 'privileged/target_task' column; "
                "make the env with mode='data_collection'"
            )
        actions = np.zeros(self.env.action_space.shape, dtype=np.float32)
        done = []
        for i in range(self.env.num_envs):
            info = {
                k: v[i][0]
                for k, v in info_dict.items()
                if not k.startswith('_')
            }
            if info['step_idx'] == 0:
                if self.type == 'markov_oracle':
                    self._xi[i] = self.rng.uniform(0, self.action_noise)
                task = info['privileged/target_task']
                self._agents[i] = self._oracle_agents[task][i]
                self._agents[i].reset(None, info)

            if self.rng.uniform(0, 1) < self.p_random_action:
                action = self.env.single_action_space.sample()
            else:
                action = np.array(self._agents[i].select_action(None, info))
                if self.type == 'markov_oracle':
                    xi = self._xi[i]
                    action = action + self.rng.normal(
                        0, [xi, xi, xi, xi * 3, xi * 10], action.shape
                    )
            actions[i] = np.clip(action, -1, 1)

            if self._agents[i].done:
                done.append(i)
        if done:
            cols = set_new_target(self.env, done)
            for i in done:
                agent_info = {k: v[i] for k, v in cols.items()}
                task = agent_info['privileged/target_task']
                self._agents[i] = self._oracle_agents[task][i]
                self._agents[i].reset(agent_info['observation'], agent_info)
        return actions
