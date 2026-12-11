"""Tests for policy module."""

from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from gymnasium import spaces as gym_spaces

from stable_worldmodel.policy import (
    BasePolicy,
    ExpertPolicy,
    FeedForwardPolicy,
    PlanConfig,
    RandomPolicy,
    WorldModelPolicy,
)


###########################
## PlanConfig Tests      ##
###########################


def test_plan_config_properties():
    """Test PlanConfig dataclass properties."""
    config = PlanConfig(horizon=10, receding_horizon=5)
    assert config.horizon == 10
    assert config.receding_horizon == 5
    assert config.history_len == 1
    assert config.action_block == 1
    assert config.warm_start is True
    assert config.plan_len == 10  # horizon * action_block


def test_plan_config_with_action_block():
    """Test PlanConfig with custom action_block."""
    config = PlanConfig(horizon=10, receding_horizon=5, action_block=2)
    assert config.plan_len == 20


def test_plan_config_frozen():
    """Test that PlanConfig is immutable."""
    config = PlanConfig(horizon=10, receding_horizon=5)
    with pytest.raises(Exception):  # FrozenInstanceError
        config.horizon = 20


@pytest.mark.parametrize('history_len', [0, -1])
def test_plan_config_rejects_non_positive_history_len(history_len):
    with pytest.raises(ValueError, match='history_len'):
        PlanConfig(horizon=10, receding_horizon=5, history_len=history_len)


###########################
## BasePolicy Tests      ##
###########################


def test_base_policy_init():
    """Test BasePolicy initialization."""
    policy = BasePolicy()
    assert policy.env is None
    assert policy.type == 'base'


def test_base_policy_kwargs():
    """Test BasePolicy with kwargs."""
    policy = BasePolicy(custom_arg='value', another=42)
    assert policy.custom_arg == 'value'
    assert policy.another == 42


def test_base_policy_get_action_not_implemented():
    """Test that BasePolicy.get_action raises NotImplementedError."""
    policy = BasePolicy()
    with pytest.raises(NotImplementedError):
        policy.get_action({})


def test_base_policy_set_env():
    """Test BasePolicy.set_env method."""
    policy = BasePolicy()
    mock_env = MagicMock()
    policy.set_env(mock_env)
    assert policy.env is mock_env


###########################
## RandomPolicy Tests    ##
###########################


def test_random_policy_init():
    """Test RandomPolicy initialization."""
    policy = RandomPolicy()
    assert policy.type == 'random'
    assert policy.seed is None


def test_random_policy_with_seed():
    """Test RandomPolicy with seed."""
    policy = RandomPolicy(seed=42)
    assert policy.seed == 42


def test_random_policy_get_action():
    """Test RandomPolicy.get_action method."""
    policy = RandomPolicy()
    mock_env = MagicMock()
    mock_env.action_space.sample.return_value = np.array([0.5, 0.5])
    policy.set_env(mock_env)

    action = policy.get_action({})
    mock_env.action_space.sample.assert_called_once()
    np.testing.assert_array_equal(action, np.array([0.5, 0.5]))


def test_random_policy_set_seed():
    """Test that set_env auto-applies the constructor seed to the action space."""
    policy = RandomPolicy(seed=123)
    mock_env = MagicMock()
    policy.set_env(mock_env)
    mock_env.action_space.seed.assert_called_once_with(123)


def test_random_policy_set_env_no_seed_skips_seeding():
    """Test that set_env does not seed the action space when seed is None."""
    policy = RandomPolicy()
    mock_env = MagicMock()
    policy.set_env(mock_env)
    mock_env.action_space.seed.assert_not_called()


###########################
## ExpertPolicy Tests    ##
###########################


def test_expert_policy_init():
    """Test ExpertPolicy initialization."""
    policy = ExpertPolicy()
    assert policy.type == 'expert'


def test_expert_policy_get_action():
    """Test ExpertPolicy.get_action method returns None (placeholder)."""
    policy = ExpertPolicy()
    result = policy.get_action({}, goal_obs={})
    assert result is None


###########################
## _prepare_info Tests   ##
###########################


class MockTransformable:
    """Mock class implementing Transformable protocol."""

    def __init__(self, scale: float = 2.0):
        self.scale = scale

    def transform(self, x: np.ndarray) -> np.ndarray:
        return x * self.scale

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return x / self.scale


def test_prepare_info_basic():
    """Test _prepare_info with basic numpy array conversion."""
    policy = BasePolicy()
    info = {'state': np.array([1.0, 2.0, 3.0], dtype=np.float32)}
    result = policy._prepare_info(info)
    assert torch.is_tensor(result['state'])
    torch.testing.assert_close(result['state'], torch.tensor([1.0, 2.0, 3.0]))


def test_prepare_info_with_process():
    """Test _prepare_info with process dict."""
    policy = BasePolicy()
    policy.process = {'state': MockTransformable(scale=2.0)}
    info = {'state': np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)}
    result = policy._prepare_info(info)
    expected = torch.tensor([[2.0, 4.0], [6.0, 8.0]])
    torch.testing.assert_close(result['state'], expected)


def test_prepare_info_with_process_3d():
    """Test _prepare_info with process dict and 3D array (flattening)."""
    policy = BasePolicy()
    policy.process = {'state': MockTransformable(scale=2.0)}
    # Shape: (batch=2, time=2, features=3)
    info = {
        'state': np.array(
            [
                [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
            ],
            dtype=np.float32,
        )
    }
    result = policy._prepare_info(info)
    # Should preserve shape after processing
    assert result['state'].shape == (2, 2, 3)


def test_prepare_info_process_non_numpy_raises():
    """Test _prepare_info raises ValueError for non-numpy in process."""
    policy = BasePolicy()
    policy.process = {'state': MockTransformable()}
    info = {'state': torch.tensor([1.0, 2.0])}  # Tensor instead of numpy
    with pytest.raises(ValueError, match='Expected numpy array'):
        policy._prepare_info(info)


def test_prepare_info_with_block_aggregated_key():
    """Process keys whose last dim is a multiple of n_features_in_ flatten to (-1, n_features_in_).

    Mirrors the action history path where HistoryBuffer with block_keys=('action',)
    returns shape (n_envs, k, action_block * D) but the scaler was fit on D features.
    """
    policy = BasePolicy()
    scaler = MockTransformable(scale=2.0)
    scaler.n_features_in_ = 2  # sklearn convention
    policy.process = {'action': scaler}
    # Shape: (n_envs=1, k=2, action_block * D = 2 * 2 = 4)
    info = {
        'action': np.array(
            [[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]],
            dtype=np.float32,
        )
    }
    result = policy._prepare_info(info)
    assert result['action'].shape == (1, 2, 4)
    expected = torch.tensor([[[2.0, 4.0, 6.0, 8.0], [10.0, 12.0, 14.0, 16.0]]])
    torch.testing.assert_close(result['action'], expected)


def test_prepare_info_string_dtype_not_converted():
    """Test _prepare_info doesn't convert string arrays to tensor."""
    policy = BasePolicy()
    info = {'name': np.array(['test', 'name'])}
    result = policy._prepare_info(info)
    # String arrays should not be converted
    assert isinstance(result['name'], np.ndarray)


def test_prepare_info_non_numpy_passthrough():
    """Test _prepare_info passes through non-numpy types without process."""
    policy = BasePolicy()
    info = {'tensor': torch.tensor([1.0, 2.0]), 'scalar': 42}
    result = policy._prepare_info(info)
    assert torch.is_tensor(result['tensor'])
    assert result['scalar'] == 42


###########################
## FeedForwardPolicy     ##
###########################


class MockActionableModel(torch.nn.Module):
    """Mock model implementing Actionable protocol."""

    def __init__(self, action_dim: int = 2):
        super().__init__()
        self.linear = torch.nn.Linear(4, action_dim)
        self.action_dim = action_dim

    def get_action(self, info: dict) -> torch.Tensor:
        # Return fixed action for testing
        batch_size = info.get('pixels', info.get('goal')).shape[0]
        return torch.zeros(batch_size, self.action_dim)


def test_feedforward_policy_init():
    """Test FeedForwardPolicy initialization."""
    model = MockActionableModel()
    policy = FeedForwardPolicy(model=model)
    assert policy.type == 'feed_forward'
    assert policy.model is model
    assert policy.process == {}
    assert policy.transform == {}


def test_feedforward_policy_init_with_process_transform():
    """Test FeedForwardPolicy initialization with process and transform."""
    model = MockActionableModel()
    process = {'action': MockTransformable()}
    transform = {'pixels': lambda x: x}
    policy = FeedForwardPolicy(
        model=model, process=process, transform=transform
    )
    assert policy.process is process
    assert policy.transform is transform


def test_feedforward_policy_get_action():
    """Test FeedForwardPolicy.get_action method."""
    model = MockActionableModel(action_dim=2)
    policy = FeedForwardPolicy(model=model)

    mock_env = MagicMock()
    mock_env.action_space.shape = (2,)
    policy.set_env(mock_env)

    info = {
        'pixels': np.random.rand(1, 64, 64, 3).astype(np.float32),
        'goal': np.random.rand(1, 64, 64, 3).astype(np.float32),
    }
    action = policy.get_action(info)
    assert isinstance(action, np.ndarray)
    assert action.shape == (1, 2)


def test_feedforward_policy_get_action_with_process():
    """Test FeedForwardPolicy.get_action with action post-processing."""
    model = MockActionableModel(action_dim=2)
    process = {'action': MockTransformable(scale=2.0)}
    policy = FeedForwardPolicy(model=model, process=process)

    mock_env = MagicMock()
    mock_env.action_space.shape = (2,)
    policy.set_env(mock_env)

    info = {
        'pixels': np.random.rand(1, 64, 64, 3).astype(np.float32),
        'goal': np.random.rand(1, 64, 64, 3).astype(np.float32),
    }
    action = policy.get_action(info)
    # Action should be inverse transformed (divided by 2)
    np.testing.assert_array_equal(action, np.zeros((1, 2)))


def test_feedforward_policy_no_env_raises():
    """Test FeedForwardPolicy env is None by default."""
    model = MockActionableModel()
    policy = FeedForwardPolicy(model=model)
    assert policy.env is None


def test_feedforward_policy_no_goal_raises():
    """Test FeedForwardPolicy.get_action raises without goal."""
    model = MockActionableModel()
    policy = FeedForwardPolicy(model=model)
    mock_env = MagicMock()
    policy.set_env(mock_env)
    with pytest.raises(AssertionError, match="'goal' must be provided"):
        policy.get_action({'pixels': np.array([1.0])})


###########################
## WorldModelPolicy      ##
###########################


class MockSolver:
    """Mock Solver for testing implementing Solver protocol."""

    def __init__(self):
        self.configured = False
        self._action_space = None
        self._n_envs = 1
        self._config = None
        self.call_count = 0
        self.last_batch_size = None

    def configure(self, *, action_space, n_envs, config):
        self.configured = True
        self._action_space = action_space
        self._n_envs = n_envs
        self._config = config

    @property
    def action_dim(self) -> int:
        return self._action_space.shape[0] * self._config.action_block

    @property
    def n_envs(self) -> int:
        return self._n_envs

    @property
    def horizon(self) -> int:
        return self._config.horizon

    def solve(self, info_dict, init_action=None):
        action_dim = self._action_space.shape[0]
        batch = (
            len(next(iter(info_dict.values()))) if info_dict else self._n_envs
        )
        self.call_count += 1
        self.last_batch_size = batch
        return {
            'actions': torch.zeros(batch, self._config.horizon, action_dim)
        }

    def __call__(self, info_dict, init_action=None):
        return self.solve(info_dict, init_action)


def test_worldmodel_policy_init():
    """Test WorldModelPolicy initialization."""
    solver = MockSolver()
    config = PlanConfig(horizon=10, receding_horizon=2, action_block=2)
    policy = WorldModelPolicy(solver=solver, config=config)

    assert policy.type == 'world_model'
    assert policy.solver is solver
    assert policy.cfg is config
    assert policy.process == {}
    assert policy.transform == {}


def test_worldmodel_policy_flatten_receding_horizon():
    """Test WorldModelPolicy.flatten_receding_horizon property."""
    solver = MockSolver()
    config = PlanConfig(horizon=10, receding_horizon=2, action_block=3)
    policy = WorldModelPolicy(solver=solver, config=config)
    assert policy.flatten_receding_horizon == 6  # 2 * 3


def test_worldmodel_policy_set_env():
    """Test WorldModelPolicy.set_env configures solver."""
    solver = MockSolver()
    config = PlanConfig(horizon=10, receding_horizon=2)
    policy = WorldModelPolicy(solver=solver, config=config)

    mock_env = MagicMock()
    mock_env.num_envs = 4
    mock_env.action_space = gym_spaces.Box(low=-1, high=1, shape=(2,))
    mock_env.single_action_space = mock_env.action_space
    policy.set_env(mock_env)

    assert solver.configured
    assert solver.n_envs == 4
    assert policy._action_buffer is not None


def test_worldmodel_policy_gives_solver_bounds_in_normalized_action_space():
    """The solver plans normalized actions (get_action inverse-transforms the
    plan), so a solver that clips candidates must get the env bounds in that
    space, not the raw ones."""
    from stable_worldmodel.data.normalization import ZScoreScaler

    scaler = ZScoreScaler(
        mean=np.array([[0.3, -0.2]]), std=np.array([[0.2, 0.5]])
    )
    solver = MockSolver()
    policy = WorldModelPolicy(
        solver=solver,
        config=PlanConfig(horizon=10, receding_horizon=2),
        process={'action': scaler},
    )

    mock_env = MagicMock()
    mock_env.num_envs = 3
    mock_env.action_space = gym_spaces.Box(low=-1, high=1, shape=(3, 2))
    policy.set_env(mock_env)

    space = solver._action_space
    assert space.shape == (3, 2)
    np.testing.assert_allclose(
        space.low[0], [(-1 - 0.3) / 0.2, (-1 + 0.2) / 0.5], rtol=1e-6
    )
    np.testing.assert_allclose(
        space.high[0], [(1 - 0.3) / 0.2, (1 + 0.2) / 0.5], rtol=1e-6
    )

    # Without an action scaler the raw space is passed through.
    plain = MockSolver()
    WorldModelPolicy(
        solver=plain, config=PlanConfig(horizon=10, receding_horizon=2)
    ).set_env(mock_env)
    assert plain._action_space is mock_env.action_space


def test_worldmodel_policy_history_buffer_max_len():
    """Auto-derived max_len is the smallest capacity yielding history_len
    strided frames: (history_len - 1) * action_block + 1. The leaving-block
    windows sit strictly between the frames, so no extra entries are needed
    for the history_len - 1 action blocks."""
    solver = MockSolver()
    config = PlanConfig(
        horizon=10, receding_horizon=2, history_len=4, action_block=3
    )
    policy = WorldModelPolicy(solver=solver, config=config)

    mock_env = MagicMock()
    mock_env.num_envs = 1
    mock_env.action_space = gym_spaces.Box(low=-1, high=1, shape=(2,))
    mock_env.single_action_space = mock_env.action_space
    policy.set_env(mock_env)

    assert policy._history_buffer is not None
    assert policy._history_buffer.max_len == 10  # (4 - 1) * 3 + 1

    for i in range(10):
        policy._history_buffer.append(
            {'action': np.full((1, 1, 2), i, dtype=np.float32)}
        )
    out = policy._history_buffer.get(config.history_len)
    assert out is not None
    # (n_envs, history_len - 1, action_block * D): blocks between frames
    assert out['action'].shape == (1, 3, 6)


def test_worldmodel_policy_history_max_len_explicit():
    """Explicit history_max_len overrides the auto-derivation."""
    solver = MockSolver()
    config = PlanConfig(
        horizon=10,
        receding_horizon=2,
        history_len=3,
        history_max_len=20,
        action_block=2,
    )
    policy = WorldModelPolicy(solver=solver, config=config)

    mock_env = MagicMock()
    mock_env.num_envs = 1
    mock_env.action_space = gym_spaces.Box(low=-1, high=1, shape=(2,))
    mock_env.single_action_space = mock_env.action_space
    policy.set_env(mock_env)

    assert policy._history_buffer.max_len == 20


def test_worldmodel_policy_set_env_no_num_envs():
    """Test WorldModelPolicy.set_env with env without num_envs."""
    solver = MockSolver()
    config = PlanConfig(horizon=10, receding_horizon=2)
    policy = WorldModelPolicy(solver=solver, config=config)

    mock_env = MagicMock(spec=[])  # No num_envs attribute
    mock_env.action_space = gym_spaces.Box(low=-1, high=1, shape=(2,))
    mock_env.single_action_space = mock_env.action_space
    policy.set_env(mock_env)

    assert solver.n_envs == 1  # Default


def test_worldmodel_policy_get_action():
    """Test WorldModelPolicy.get_action method."""
    solver = MockSolver()
    config = PlanConfig(horizon=10, receding_horizon=2, action_block=1)
    policy = WorldModelPolicy(solver=solver, config=config)

    mock_env = MagicMock()
    mock_env.num_envs = 1
    mock_env.action_space = gym_spaces.Box(low=-1, high=1, shape=(2,))
    mock_env.single_action_space = mock_env.action_space
    policy.set_env(mock_env)

    info = {
        'pixels': np.random.rand(1, 1, 64, 64, 3).astype(np.float32),
        'goal': np.random.rand(1, 1, 64, 64, 3).astype(np.float32),
    }
    action = policy.get_action(info)
    assert isinstance(action, np.ndarray)
    assert action.shape == (2,)


def test_worldmodel_policy_get_action_uses_buffer():
    """Test WorldModelPolicy.get_action uses action buffer on subsequent calls."""
    solver = MockSolver()
    config = PlanConfig(horizon=10, receding_horizon=2, action_block=1)
    policy = WorldModelPolicy(solver=solver, config=config)

    mock_env = MagicMock()
    mock_env.num_envs = 1
    mock_env.action_space = gym_spaces.Box(low=-1, high=1, shape=(2,))
    mock_env.single_action_space = mock_env.action_space
    policy.set_env(mock_env)

    info = {
        'pixels': np.random.rand(1, 1, 64, 64, 3).astype(np.float32),
        'goal': np.random.rand(1, 1, 64, 64, 3).astype(np.float32),
    }

    # First call should plan
    policy.get_action(info)
    # Buffer should have receding_horizon - 1 actions left
    assert len(policy._action_buffer[0]) == 1

    # Second call should use buffer (no new planning)
    policy.get_action(info)
    assert len(policy._action_buffer[0]) == 0


def test_worldmodel_policy_get_action_with_process():
    """Test WorldModelPolicy.get_action with action post-processing."""
    solver = MockSolver()
    config = PlanConfig(horizon=10, receding_horizon=1, action_block=1)
    process = {'action': MockTransformable(scale=2.0)}
    policy = WorldModelPolicy(solver=solver, config=config, process=process)

    mock_env = MagicMock()
    mock_env.num_envs = 1
    mock_env.action_space = gym_spaces.Box(low=-1, high=1, shape=(2,))
    mock_env.single_action_space = mock_env.action_space
    policy.set_env(mock_env)

    info = {
        'pixels': np.random.rand(1, 1, 64, 64, 3).astype(np.float32),
        'goal': np.random.rand(1, 1, 64, 64, 3).astype(np.float32),
    }
    action = policy.get_action(info)
    # Action should be inverse transformed
    np.testing.assert_array_equal(action, np.zeros(2))


def test_worldmodel_policy_no_env_raises():
    """Test WorldModelPolicy.get_action fails without set_env called."""
    solver = MockSolver()
    config = PlanConfig(horizon=10, receding_horizon=2)
    policy = WorldModelPolicy(solver=solver, config=config)
    with pytest.raises((TypeError, AttributeError)):
        policy.get_action({'pixels': np.array([1.0]), 'goal': np.array([1.0])})


def test_worldmodel_policy_warm_start():
    """Test WorldModelPolicy warm start feature."""
    solver = MockSolver()
    config = PlanConfig(
        horizon=10, receding_horizon=2, action_block=1, warm_start=True
    )
    policy = WorldModelPolicy(solver=solver, config=config)

    mock_env = MagicMock()
    mock_env.num_envs = 1
    mock_env.action_space = gym_spaces.Box(low=-1, high=1, shape=(2,))
    mock_env.single_action_space = mock_env.action_space
    policy.set_env(mock_env)

    info = {
        'pixels': np.random.rand(1, 1, 64, 64, 3).astype(np.float32),
        'goal': np.random.rand(1, 1, 64, 64, 3).astype(np.float32),
    }

    # First call triggers planning
    policy.get_action(info)
    # After first plan, _next_init should be set (warm start)
    assert policy._next_init is not None


def test_worldmodel_policy_selective_replan():
    """Only envs with empty buffers trigger re-planning; others keep their plan."""
    solver = MockSolver()
    config = PlanConfig(
        horizon=10, receding_horizon=3, action_block=1, warm_start=True
    )
    policy = WorldModelPolicy(solver=solver, config=config)

    mock_env = MagicMock()
    mock_env.num_envs = 2
    mock_env.action_space = gym_spaces.Box(low=-1, high=1, shape=(2, 2))
    mock_env.single_action_space = gym_spaces.Box(low=-1, high=1, shape=(2,))
    policy.set_env(mock_env)

    info = {
        'pixels': np.random.rand(2, 1, 64, 64, 3).astype(np.float32),
        'goal': np.random.rand(2, 1, 64, 64, 3).astype(np.float32),
    }

    # First call: both envs have empty buffers -> solver gets batch=2
    policy.get_action(info)
    assert solver.call_count == 1
    assert solver.last_batch_size == 2
    # receding_horizon=3, one action popped -> 2 left in each buffer
    assert len(policy._action_buffer[0]) == 2
    assert len(policy._action_buffer[1]) == 2
    # _next_init persists for all envs after warm-start
    assert policy._next_init is not None
    assert policy._next_init.shape[0] == 2

    # Simulate env 0 needing re-plan early (e.g., terminated/reset) by clearing its buffer
    policy._action_buffer[0].clear()
    next_init_before = policy._next_init.clone()

    # Second call: only env 0 needs re-plan -> solver gets batch=1
    policy.get_action(info)
    assert solver.call_count == 2
    assert solver.last_batch_size == 1
    # env 0 re-planned (3 actions, 1 popped -> 2 remaining)
    assert len(policy._action_buffer[0]) == 2
    # env 1 continued draining its old plan (2 -> 1)
    assert len(policy._action_buffer[1]) == 1
    # env 1's warm-start slot should be untouched; env 0's slot was overwritten
    assert torch.equal(policy._next_init[1], next_init_before[1])


def test_worldmodel_policy_no_warm_start():
    """Test WorldModelPolicy without warm start."""
    solver = MockSolver()
    config = PlanConfig(
        horizon=10, receding_horizon=2, action_block=1, warm_start=False
    )
    policy = WorldModelPolicy(solver=solver, config=config)

    mock_env = MagicMock()
    mock_env.num_envs = 1
    mock_env.action_space = gym_spaces.Box(low=-1, high=1, shape=(2,))
    mock_env.single_action_space = mock_env.action_space
    policy.set_env(mock_env)

    info = {
        'pixels': np.random.rand(1, 1, 64, 64, 3).astype(np.float32),
        'goal': np.random.rand(1, 1, 64, 64, 3).astype(np.float32),
    }

    policy.get_action(info)
    # Without warm start, _next_init should be None
    assert policy._next_init is None


###############################################
## WorldModelPolicy warm-start from actor   ##
###############################################


class MockActionableCostableModel(torch.nn.Module):
    """Mock model implementing both Costable and Actionable protocols."""

    def __init__(self, action_dim: int = 2, fill_value: float = 0.5):
        super().__init__()
        self.action_dim = action_dim
        self.fill_value = fill_value
        self.get_action_calls: list[int] = []  # records horizon per call

    def get_action(
        self,
        info_dict: dict,
        horizon: int = 1,
        prefix_actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.get_action_calls.append(horizon)
        n_envs = next(iter(info_dict.values())).shape[0]
        actions = torch.full(
            (n_envs, horizon, self.action_dim), self.fill_value
        )
        if horizon == 1:
            return actions[:, 0]
        return actions

    def get_cost(
        self, _info_dict: dict, action_candidates: torch.Tensor
    ) -> torch.Tensor:
        B, N = action_candidates.shape[:2]
        return torch.zeros(B, N)


class MockSolverWithWarmStart:
    """Mock solver that calls prepare_init_action exactly as real solvers do."""

    def __init__(self, model):
        self.model = model
        self.received_init_action = None

    def configure(self, *, action_space, n_envs, config):
        self._n_envs = n_envs
        self._config = config
        self._action_space = action_space
        self._action_dim = int(np.prod(action_space.shape))

    @property
    def action_dim(self) -> int:
        return self._action_dim * self._config.action_block

    @property
    def n_envs(self) -> int:
        return self._n_envs

    @property
    def horizon(self) -> int:
        return self._config.horizon

    def solve(self, info_dict: dict, init_action=None) -> dict:
        from stable_worldmodel.planning.solver.utils import prepare_init_action

        init_action = prepare_init_action(
            self.model,
            info_dict,
            init_action,
            self.horizon,
            n_envs=self.n_envs,
            action_dim=self.action_dim,
        )
        self.received_init_action = init_action
        return {
            'actions': torch.zeros(
                self._n_envs, self._config.horizon, self._action_dim
            )
        }

    def __call__(self, info_dict, init_action=None):
        return self.solve(info_dict, init_action)


@pytest.fixture
def actionable_setup():
    """Common setup: 1 env, horizon=5, receding_horizon=2, action_dim=2."""
    action_dim = 2
    model = MockActionableCostableModel(action_dim=action_dim, fill_value=0.5)
    solver = MockSolverWithWarmStart(model)
    config = PlanConfig(
        horizon=5, receding_horizon=2, action_block=1, warm_start=True
    )
    policy = WorldModelPolicy(solver=solver, config=config)
    mock_env = MagicMock()
    mock_env.num_envs = 1
    mock_env.action_space = gym_spaces.Box(low=-1, high=1, shape=(action_dim,))
    mock_env.single_action_space = mock_env.action_space
    policy.set_env(mock_env)
    info = {
        'pixels': np.random.rand(1, 1, 64, 64, 3).astype(np.float32),
        'goal': np.random.rand(1, 1, 64, 64, 3).astype(np.float32),
    }
    return policy, solver, model, info


def test_worldmodel_policy_warmstart_calls_get_action(actionable_setup):
    """On the first plan, model.get_action is called for the full horizon."""
    policy, solver, model, info = actionable_setup

    policy.get_action(info)

    assert len(model.get_action_calls) == 1
    assert model.get_action_calls[0] == policy.cfg.horizon  # full horizon = 5


def test_worldmodel_policy_warmstart_init_action_shape(actionable_setup):
    """Solver receives an init_action of shape (n_envs, horizon, action_dim)."""
    policy, solver, model, info = actionable_setup

    policy.get_action(info)

    assert solver.received_init_action is not None
    assert solver.received_init_action.shape == (1, 5, 2)


def test_worldmodel_policy_warmstart_init_action_values(actionable_setup):
    """init_action passed to solver matches model.get_action output."""
    policy, solver, model, info = actionable_setup

    policy.get_action(info)

    expected = torch.full((1, 5, 2), 0.5)
    torch.testing.assert_close(solver.received_init_action, expected)


def test_worldmodel_policy_warmstart_extends_partial_plan(actionable_setup):
    """On re-plan, warm-start extends the partial previous plan with actor tail."""
    policy, solver, model, info = actionable_setup

    # horizon=5, receding_horizon=2 → _next_init will have 3 steps after first plan
    policy.get_action(
        info
    )  # triggers first plan; buffer has 2, pops 1 → 1 left
    policy.get_action(info)  # drains buffer; no replan
    # buffer is now empty, _next_init.shape == (1, 3, 2)
    assert policy._next_init.shape == (1, 3, 2)

    model.get_action_calls.clear()

    policy.get_action(info)  # triggers second plan

    # Actor fills only the remaining 2 steps
    assert len(model.get_action_calls) == 1
    assert model.get_action_calls[0] == 2

    # Solver receives a full 5-step init_action (3 from prev plan + 2 from actor)
    assert solver.received_init_action.shape == (1, 5, 2)


def test_worldmodel_policy_no_warmstart_without_actionable():
    """Solver receives a full zero init_action when model does not implement Actionable."""
    non_actionable_model = MagicMock(spec=['get_cost'])
    solver = MockSolverWithWarmStart(model=non_actionable_model)
    config = PlanConfig(
        horizon=5, receding_horizon=2, action_block=1, warm_start=False
    )
    policy = WorldModelPolicy(solver=solver, config=config)
    mock_env = MagicMock()
    mock_env.num_envs = 1
    mock_env.action_space = gym_spaces.Box(low=-1, high=1, shape=(2,))
    mock_env.single_action_space = mock_env.action_space
    policy.set_env(mock_env)
    info = {
        'pixels': np.random.rand(1, 1, 64, 64, 3).astype(np.float32),
        'goal': np.random.rand(1, 1, 64, 64, 3).astype(np.float32),
    }

    policy.get_action(info)

    assert solver.received_init_action.shape == (1, 5, 2)
    assert solver.received_init_action.eq(0).all()


#########################################
## Planning-time history (history_len) ##
#########################################


class RecordingBlockSolver:
    """MockSolver variant for history tests: records every received info
    dict and returns call-tagged actions in blocked solver space
    (base_action_dim * action_block), so executed blocks are identifiable."""

    def __init__(self):
        self.received = []
        self._config = None

    def configure(self, *, action_space, n_envs, config):
        self._action_space = action_space
        self._n_envs = n_envs
        self._config = config

    @property
    def action_dim(self) -> int:
        return self._action_space.shape[-1] * self._config.action_block

    @property
    def n_envs(self) -> int:
        return self._n_envs

    @property
    def horizon(self) -> int:
        return self._config.horizon

    def solve(self, info_dict, init_action=None):
        self.received.append(
            {
                k: (v.clone() if torch.is_tensor(v) else v)
                for k, v in info_dict.items()
            }
        )
        batch = len(next(iter(info_dict.values())))
        base = 1000.0 * len(self.received)
        actions = base + torch.arange(
            batch * self._config.horizon * self.action_dim,
            dtype=torch.float32,
        ).reshape(batch, self._config.horizon, self.action_dim)
        return {'actions': actions}

    def __call__(self, info_dict, init_action=None):
        return self.solve(info_dict, init_action)


def _history_env(n_envs=1):
    mock_env = MagicMock()
    mock_env.num_envs = n_envs
    mock_env.single_action_space = gym_spaces.Box(low=-1, high=1, shape=(2,))
    if n_envs == 1:
        mock_env.action_space = mock_env.single_action_space
    else:
        mock_env.action_space = gym_spaces.Box(
            low=-1, high=1, shape=(n_envs, 2)
        )
    return mock_env


def _step_info(step, n_envs=1, action=None):
    """Env-step info: pixels tagged with the step index; ``action`` is the
    env echo of the previously executed action (NaN at reset, like
    EverythingToInfoWrapper)."""
    if action is None:
        action = np.full((n_envs, 1, 2), np.nan, dtype=np.float32)
    return {
        'pixels': np.full((n_envs, 1, 8, 8, 3), float(step), dtype=np.float32),
        'goal': np.zeros((n_envs, 1, 8, 8, 3), dtype=np.float32),
        'action': np.asarray(action, dtype=np.float32).reshape(n_envs, 1, 2),
    }


def _history_policy(n_envs=1, history_len=3):
    solver = RecordingBlockSolver()
    config = PlanConfig(
        horizon=4,
        receding_horizon=3,
        history_len=history_len,
        action_block=2,
    )
    policy = WorldModelPolicy(solver=solver, config=config)
    policy.set_env(_history_env(n_envs))
    return policy, solver


def test_history_len_one_keeps_single_frame_surface():
    """Default history_len=1 is surface-compatible with the old behavior:
    single-frame pixels, no action_history key, no history buffer."""
    policy, solver = _history_policy(history_len=1)
    assert policy._history_buffer is None

    info = {
        'pixels': np.random.rand(1, 1, 8, 8, 3).astype(np.float32),
        'goal': np.random.rand(1, 1, 8, 8, 3).astype(np.float32),
    }
    policy.get_action(info)

    rec = solver.received[0]
    assert rec['pixels'].shape[1] == 1
    assert 'action_history' not in rec


def test_history_stacks_block_boundary_frames_and_executed_blocks():
    """At a replan the solver receives the frames at the last history_len
    block boundaries and the executed solver-space blocks between them."""
    policy, solver = _history_policy()

    action = None
    for step in range(7):  # replans at steps 0 and 6 (receding 3 * block 2)
        action = policy.get_action(_step_info(step, action=action))

    assert len(solver.received) == 2

    # episode start: a single real frame, no padding, no action history
    first = solver.received[0]
    torch.testing.assert_close(first['pixels'][0, :, 0, 0, 0], torch.zeros(1))
    assert 'action_history' not in first

    # second replan: frames at block boundaries 2, 4, 6
    second = solver.received[1]
    torch.testing.assert_close(
        second['pixels'][0, :, 0, 0, 0], torch.tensor([2.0, 4.0, 6.0])
    )
    # executed blocks between those frames are the first plan's blocked
    # rows 1 and 2 (row r covers env steps 2r, 2r+1), echoed back by the
    # env one step later
    plan0 = 1000.0 + torch.arange(16, dtype=torch.float32).reshape(4, 4)
    torch.testing.assert_close(second['action_history'][0], plan0[1:3])


def test_history_flush_resets_to_single_reset_frame():
    """_needs_flush clears the history; the reset frame enters exactly once
    and the immediate replan sees only that frame, with no stale context
    and no action history."""
    policy, solver = _history_policy()

    action = None
    for step in range(7):
        action = policy.get_action(_step_info(step, action=action))

    reset_info = _step_info(99)  # NaN action echo, like a real reset
    reset_info['_needs_flush'] = np.array([True])
    policy.get_action(reset_info)

    assert len(policy._history_buffer._buffers[0]) == 1
    rec = solver.received[-1]
    torch.testing.assert_close(
        rec['pixels'][0, :, 0, 0, 0], torch.full((1,), 99.0)
    )
    assert 'action_history' not in rec


def test_history_dead_env_not_replanned():
    """Dead envs are excluded from the replan batch and its history rows."""
    policy, solver = _history_policy(n_envs=2)

    info = _step_info(0, n_envs=2)
    info['terminated'] = np.array([False, True])
    policy.get_action(info)

    rec = solver.received[0]
    assert rec['pixels'].shape[0] == 1
    assert rec['pixels'].shape[1] == 1  # first plan: 1-frame context
    assert 'action_history' not in rec


def test_history_selective_replan_uses_env_own_history():
    """A desynchronized env replans from its own per-env history; the other
    env's buffers and plan are untouched (no cross-env coupling)."""
    policy, solver = _history_policy(n_envs=2)

    action = None
    action = policy.get_action(_step_info(0, n_envs=2, action=action))
    # env 0 forced to replan mid-block (e.g. external reset of its plan)
    policy._action_buffer[0].clear()
    policy.get_action(_step_info(1, n_envs=2, action=action))

    rec = solver.received[-1]
    assert rec['pixels'].shape[0] == 1
    # env 0 has entries for steps 0 and 1 only: one strided frame (step 1)
    # and no executed blocks yet -> 1-frame context, no action history
    torch.testing.assert_close(rec['pixels'][0, :, 0, 0, 0], torch.ones(1))
    assert 'action_history' not in rec
    # env 1 kept draining its plan
    assert len(policy._action_buffer[1]) == 4


def test_history_context_grows_without_padding():
    """Early replans receive only the real frames accumulated so far: the
    context grows 1 -> history_len across block boundaries, with no
    synthetic frames and an action history of matching length."""
    solver = RecordingBlockSolver()
    config = PlanConfig(
        horizon=4,
        receding_horizon=1,
        history_len=3,
        action_block=2,
    )
    policy = WorldModelPolicy(solver=solver, config=config)
    policy.set_env(_history_env())

    action = None
    for step in range(7):  # replans every 2 steps: 0, 2, 4, 6
        action = policy.get_action(_step_info(step, action=action))

    frames = [rec['pixels'][0, :, 0, 0, 0] for rec in solver.received]
    torch.testing.assert_close(frames[0], torch.tensor([0.0]))
    torch.testing.assert_close(frames[1], torch.tensor([0.0, 2.0]))
    torch.testing.assert_close(frames[2], torch.tensor([0.0, 2.0, 4.0]))
    torch.testing.assert_close(frames[3], torch.tensor([2.0, 4.0, 6.0]))

    assert 'action_history' not in solver.received[0]
    assert solver.received[1]['action_history'].shape == (1, 1, 4)
    assert solver.received[2]['action_history'].shape == (1, 2, 4)
    assert solver.received[3]['action_history'].shape == (1, 2, 4)


def test_history_mixed_fill_batch_pads_only_short_env():
    """When a replan batch mixes a freshly reset env with a full-history
    env, the context length follows the fullest env and only the short
    env is padded (repeat-oldest frames, zero action blocks)."""
    policy, solver = _history_policy(n_envs=2)

    action = None
    for step in range(7):
        action = policy.get_action(_step_info(step, n_envs=2, action=action))

    # env 0 resets (flush); env 1 is forced to replan alongside it
    policy._action_buffer[1].clear()
    info = _step_info(99, n_envs=2)
    info['_needs_flush'] = np.array([True, False])
    policy.get_action(info)

    rec = solver.received[-1]
    assert rec['pixels'].shape[0] == 2
    # short env: its single real frame repeated, zero action blocks
    torch.testing.assert_close(
        rec['pixels'][0, :, 0, 0, 0], torch.full((3,), 99.0)
    )
    torch.testing.assert_close(rec['action_history'][0], torch.zeros(2, 4))
    # full env: real strided frames from its own past
    torch.testing.assert_close(
        rec['pixels'][1, :, 0, 0, 0], torch.tensor([3.0, 5.0, 99.0])
    )
