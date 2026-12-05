"""The OGBench ids on stable-envs against the old SWM envs.

The old envs (``legacy/ogbench_*.py``) step OGBench, so they are the
reference for observations, rewards, info columns and variation spaces. The
rollout tests write the new State into the old env before each step and
step both with the same action, so each step compares one transition from
the same state.
"""

import importlib
import warnings
from importlib.metadata import version

import gymnasium as gym
import numpy as np
import pytest
import torch

# stable-envs (and its tensordict and triton) loads before MuJoCo: the other
# order crashes the import of triton.
snv = pytest.importorskip('stable_envs')
pytest.importorskip('ogbench')
pytest.importorskip('dm_control')
# stable-envs' OGBench classes need the MuJoCo of the ogbench extra.
if version('mujoco') != '3.17.0':
    pytest.skip('needs the ogbench extra', allow_module_level=True)

import mujoco  # noqa: E402

import stable_worldmodel as swm  # noqa: E402
from stable_worldmodel.envs.snv import RECORDS, SnvEnv  # noqa: E402
from stable_worldmodel.envs.snv.ogbench import (  # noqa: E402
    UNMAPPED_LEAVES,
    set_new_target,
)
from stable_worldmodel.policy import OGBenchExpert, RandomPolicy  # noqa: E402
from stable_worldmodel.world import EnvPool, SnvPool  # noqa: E402

from .legacy.ogbench_cube import CubeEnv  # noqa: E402
from .legacy.ogbench_expert import (  # noqa: E402
    ExpertPolicy as LegacyOGBenchExpert,
)
from .legacy.ogbench_maze import MazeEnv  # noqa: E402
from .legacy.ogbench_scene import SceneEnv  # noqa: E402

OLD = {
    'swm/OGBCube-v0': CubeEnv,
    'swm/OGBScene-v0': SceneEnv,
    'swm/OGBMaze-v0': MazeEnv,
}
IDS = list(OLD)
CASES = [
    ('swm/OGBCube-v0', {}),
    ('swm/OGBCube-v0', {'ob_type': 'pixels'}),
    ('swm/OGBCube-v0', {'mode': 'data_collection'}),
    ('swm/OGBScene-v0', {}),
    ('swm/OGBScene-v0', {'ob_type': 'pixels'}),
    ('swm/OGBScene-v0', {'mode': 'data_collection'}),
    ('swm/OGBMaze-v0', {}),
    ('swm/OGBMaze-v0', {'ob_type': 'pixels'}),
    ('swm/OGBMaze-v0', {'loco_env_type': 'ant', 'maze_type': 'medium'}),
    (
        'swm/OGBMaze-v0',
        {'ob_type': 'pixels', 'loco_env_type': 'ant', 'maze_type': 'medium'},
    ),
    (
        'swm/OGBMaze-v0',
        {'loco_env_type': 'humanoid', 'maze_type': 'medium'},
    ),
]
CASE_IDS = [
    f'{i.split("/")[1]}-{"-".join(map(str, k.values()))}' for i, k in CASES
]
N = 3
STEPS = 200
# The cube yaw (cos, sin) in the Cube and Scene state observations.
CUBE_YAW = slice(26, 28)
# The old SWM Cube drew its default cube size in float32 (0.0199999996);
# OGBench and stable-envs build the cube at 0.02. The tests give the old
# Cube OGBench's size, so that contacts compare.
OGBENCH_CUBE = {'variation_values': {'cube.size': np.array([0.02])}}
TARGET_TASKS = ('cube', 'button', 'drawer', 'window')
INTEGRATION = (
    'time',
    'qpos',
    'qvel',
    'act',
    'history',
    'warmstart',
    'ctrl',
    'qfrc_applied',
    'xfrc_applied',
    'eq_active',
    'mocap_pos',
    'mocap_quat',
    'userdata',
    'plugin',
)


def _old_id(env_id):
    old = env_id.replace('swm/', 'swm-test/Old')
    if old not in gym.registry:
        gym.register(id=old, entry_point=OLD[env_id])
    return old


def _dtype(value):
    if torch.is_tensor(value):
        return np.dtype(str(value.dtype).removeprefix('torch.'))
    if isinstance(value, list):
        return type(value[0][0])
    return np.asarray(value).dtype


def _kind(value):
    """The type of an info value. SWM's Scene gave its target indices and
    its success as Python or NumPy scalars, by the values it computed."""
    if isinstance(value, bool | np.bool_):
        return 'bool'
    if isinstance(value, int | np.integer):
        return 'int'
    return type(value)


def _world(env_id, num_envs=2, **kwargs):
    return swm.World(env_id, num_envs=num_envs, image_shape=(32, 32), **kwargs)


def _row(state, name, i):
    return snv.get_field(state, name)[i].detach().cpu().numpy()


def _write_manipulation(old, state, i):
    """Write row ``i`` of a Cube or Scene State into the old env.

    It writes the MuJoCo integration state, then the caches that OGBench's
    step reads without a forward pass (the controller sites and the gripper
    force), the previous positions, and the task target.
    """
    raw = old.unwrapped
    model, data = raw._model, raw._data
    raw._prev_qpos = _row(state, 'output/prev_qpos', i).copy()
    raw._prev_qvel = _row(state, 'output/prev_qvel', i).copy()
    scene = isinstance(raw, SceneEnv)
    if scene:
        for name in ('cur', 'prev', 'target'):
            value = _row(state, f'scene/{name}_button_states', i)
            setattr(raw, f'_{name}_button_states', value.copy())
        raw._apply_button_states()
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    parts = []
    for name in INTEGRATION:
        try:
            parts.append(_row(state, f'physics/{name}', i).reshape(-1))
        except (KeyError, ValueError, AttributeError):
            continue
    flat = np.concatenate(parts).astype(np.float64)
    assert flat.size == mujoco.mj_stateSize(model, spec)
    for _ in range(2):
        mujoco.mj_setState(model, data, flat, spec)
        mujoco.mj_forward(model, data)
    mujoco.mj_setState(model, data, flat, spec)
    positions = [raw._pinch_site_id]
    rotations = list(positions)
    if scene:
        positions += [
            raw._drawer_site_id,
            raw._window_site_id,
            raw._drawer_target_site_id,
            raw._window_target_site_id,
            *raw._button_site_ids,
        ]
        rotations += [raw._drawer_site_id, raw._window_site_id]
    data.site_xpos[positions] = _row(state, 'controller/site_xpos', i).reshape(
        -1, 3
    )
    data.site_xmat[rotations] = _row(state, 'controller/site_xmat', i).reshape(
        -1, 9
    )
    data.body('ur5e/robotiq/right_pad').cfrc_ext[:] = _row(
        state, 'output/gripper_force', i
    )
    if int(_row(state, 'task/mode', i)[0]):
        raw._mode = 'data_collection'
        raw._target_task = TARGET_TASKS[
            int(_row(state, 'task/target/task', i)[0])
        ]
        raw._target_block = int(_row(state, 'task/target/block', i)[0])
        if scene:
            raw._target_button = int(_row(state, 'task/target/button', i)[0])
            for name in ('drawer', 'window'):
                value = float(_row(state, f'scene/target_{name}_pos', i)[0])
                setattr(raw, f'_target_{name}_pos', value)
            model.site('drawer_handle_center_target').pos[1] = (
                raw._target_drawer_pos
            )
            model.site('window_handle_center_target').pos[0] = (
                raw._target_window_pos
            )


def _write_maze(old, pool, i):
    """Write the qpos, qvel and solver warm start of env ``i`` into the old
    maze env."""
    raw = old.unwrapped
    source = pool.source_info()
    qpos = source['qpos'][i].cpu().numpy()
    qvel = source['qvel'][i].cpu().numpy()
    raw.set_state(qpos, qvel)
    state = pool.env.get_state()
    raw.data.qacc_warmstart[:] = _row(state, 'simulator/warmstart', i)


def _snv_leaf(pool, path):
    """``(num_envs, ...)`` values of the stable-envs variation leaf
    ``path``."""
    layout = {p: (o, w) for p, o, w in pool.env.variation_space.flat_layout()}
    offset, width = layout[path]
    return pool.env.get_variation()[:, offset : offset + width].cpu().numpy()


def test_records():
    assert set(IDS) <= set(RECORDS)
    for env_id in IDS:
        assert gym.spec(env_id).entry_point.endswith('snv:SnvEnv')


@pytest.mark.parametrize(('env_id', 'kwargs'), CASES, ids=CASE_IDS)
def test_info_columns_match_the_old_env(env_id, kwargs):
    new = _world(env_id, **kwargs)
    old = _world(_old_id(env_id), **kwargs)
    assert isinstance(new.envs, SnvPool) and isinstance(old.envs, EnvPool)
    for world in (new, old):
        world.set_policy(RandomPolicy(seed=0))
        world.reset(seed=0)
        world.infos = world.envs.step(world.policy.get_action(None))[-1]
    assert set(new.infos) == set(old.infos)
    for key in old.infos:
        if isinstance(old.infos[key], list):
            assert isinstance(new.infos[key], list), key
            assert len(new.infos[key]) == len(old.infos[key]), key
            assert type(new.infos[key][0][0]) is type(old.infos[key][0][0])
            continue
        assert np.shape(new.infos[key]) == np.shape(old.infos[key]), key
        assert _dtype(new.infos[key]) == _dtype(old.infos[key]), key
    assert new.infos['env_name'] == old.infos['env_name']
    new.close()
    old.close()


@pytest.mark.parametrize(('env_id', 'kwargs'), CASES, ids=CASE_IDS)
def test_gym_make_matches_the_old_env(env_id, kwargs):
    infos = {}
    for name in (env_id, _old_id(env_id)):
        env = gym.make(name, **kwargs)
        obs, info = env.reset(seed=0)
        infos[name, 'space'] = env.observation_space
        infos[name, 'obs'] = obs
        infos[name, 'reset'] = info
        out = env.step(env.action_space.sample())
        infos[name, 'step'] = out[-1]
        infos[name, 'reward'] = out[1]
        env.close()
    old = _old_id(env_id)
    assert infos[env_id, 'space'] == infos[old, 'space']
    assert infos[env_id, 'space'].contains(infos[env_id, 'obs'])
    assert set(infos[env_id, 'reset']) == set(infos[old, 'reset'])
    assert type(infos[env_id, 'reward']) is type(infos[old, 'reward'])
    new, ref = infos[env_id, 'step'], infos[old, 'step']
    assert set(new) == set(ref)
    for key, value in ref.items():
        assert _kind(new[key]) == _kind(value), key
        if isinstance(value, np.ndarray):
            assert new[key].dtype == value.dtype, key
            assert new[key].shape == value.shape, key


@pytest.mark.parametrize(
    ('env_id', 'size'),
    [
        ('swm/OGBCube-v0', 224),
        ('swm/OGBScene-v0', 200),
        ('swm/OGBMaze-v0', 224),
    ],
)
def test_gym_make_render_size(env_id, size):
    env = gym.make(env_id)
    env.reset(seed=0)
    assert env.render().shape == (size, size, 3)
    env.close()


def test_maze_step_info_has_the_previous_state():
    env = gym.make('swm/OGBMaze-v0')
    state = np.array([3.0, 4.0, 0.5, -0.5])
    env.reset(seed=0, options={'state': state})
    action = np.array([0.5, -0.5], np.float32)
    first = env.step(action)[-1]
    np.testing.assert_allclose(first['prev_qpos'], state[:2])
    np.testing.assert_allclose(first['prev_qvel'], state[2:])
    second = env.step(action)[-1]
    np.testing.assert_array_equal(second['prev_qpos'], first['qpos'])
    np.testing.assert_array_equal(second['prev_qvel'], first['qvel'])
    env.close()


@pytest.mark.parametrize(
    ('env_id', 'kwargs'),
    [
        ('swm/OGBCube-v0', {}),
        ('swm/OGBScene-v0', {}),
        ('swm/OGBMaze-v0', {}),
        ('swm/OGBMaze-v0', {'ob_type': 'pixels'}),
    ],
)
def test_variation_space_keeps_the_swm_leaves(env_id, kwargs):
    pool = SnvPool(env_id, num_envs=1, **kwargs)
    old = OLD[env_id](**kwargs)
    new_space, old_space = pool.variation_space, old.variation_space
    assert isinstance(new_space, swm.spaces.Dict)
    old_space.reset()
    assert sorted(new_space.names()) == sorted(old_space.names())
    for name in old_space.names():
        a = swm.utils.get_in(new_space, name.split('.'))
        b = swm.utils.get_in(old_space, name.split('.'))
        assert type(a).__name__ == type(b).__name__, name
        if hasattr(b, 'n'):
            assert (a.n, a.value) == (b.n, b.value), name
            continue
        assert a.dtype == b.dtype, name
        np.testing.assert_allclose(a.low, b.low, err_msg=name)
        np.testing.assert_allclose(a.high, b.high, err_msg=name)
        np.testing.assert_allclose(a.value, b.value, rtol=1e-6, err_msg=name)
    pool.close()
    old.close()


@pytest.mark.parametrize('env_id', ['swm/OGBCube-v0', 'swm/OGBScene-v0'])
def test_same_state_rollout_matches_the_old_env(env_id):
    """The data-collection expert drives the new envs; the old env takes
    each new State and the same action. The cube yaw (cos, sin) of the
    observation is not compared: when the cube is tipped, the yaw of its
    quaternion is ill-conditioned, and a quaternion difference below 1e-7
    can turn it by pi. The quaternion is compared."""
    # OGBench's oracles draw from the global NumPy generator.
    np.random.seed(0)
    pool = SnvPool(env_id, num_envs=N, mode='data_collection')
    policy = OGBenchExpert(seed=0)
    policy.set_env(pool)
    _, infos = pool.reset(seed=0)
    olds = [OLD[env_id](mode='data_collection') for _ in range(N)]
    for old in olds:
        old.reset(seed=0, options=OGBENCH_CUBE if 'Cube' in env_id else {})
    start = infos['privileged/block_0_pos'][:, 0].copy()
    successes, lifted = 0, False
    for t in range(STEPS):
        action = policy.get_action(infos)
        state = pool.env.get_state()
        for i, old in enumerate(olds):
            _write_manipulation(old, state, i)
        _, _, terminated, _, infos = pool.step(action)
        for i, old in enumerate(olds):
            obs, reward, term, _, info = old.step(action[i])
            error = np.abs(infos['observation'][i, 0] - obs)
            error[CUBE_YAW] = 0.0
            assert error.max() < 1e-6, (t, i, error.max())
            assert infos['reward'][i, 0] == reward, (t, i)
            assert bool(terminated[i]) == bool(term), (t, i)
            assert bool(infos['success'][i, 0]) == bool(info['success'])
        successes += int(infos['success'][:, 0].sum())
        block = infos['privileged/block_0_pos'][:, 0]
        lifted |= bool((block[:, 2] > start[:, 2] + 0.02).any())
    assert successes > 0
    assert lifted
    pool.close()
    for old in olds:
        old.close()


@pytest.mark.parametrize(
    ('env_id', 'kwargs'),
    [
        ('swm/OGBCube-v0', {}),
        ('swm/OGBScene-v0', {}),
        ('swm/OGBCube-v0', {'reward_task_id': 2}),
    ],
    ids=['Cube', 'Scene', 'Cube-reward_task_id'],
)
def test_task_mode_same_state_rollout_matches_the_old_env(env_id, kwargs):
    """Task mode, the eval mode, with ``terminate_at_goal``. Env 0 starts
    at its goal, so it succeeds and terminates; the other envs take random
    actions. An env that terminates is not compared after that step."""
    cube = env_id == 'swm/OGBCube-v0'
    task = {} if 'reward_task_id' in kwargs else {'task_id': 2}
    olds = [OLD[env_id](**kwargs) for _ in range(N)]
    for i, old in enumerate(olds):
        old.reset(seed=i, options={**task, **(OGBENCH_CUBE if cube else {})})
    pool = SnvPool(env_id, num_envs=N, **kwargs)
    if cube:
        pool.reset(seed=0, options=task)
        # The cube of env 0 goes to its goal. As in OGBench, task mode
        # has no target_block_pos column; the goal is in the State.
        state = pool.env.get_state()
        qpos = snv.get_field(state, 'physics/qpos')
        goal = snv.get_field(state, 'task/goal_scene/qpos')
        qpos[0, 14:17] = goal[0, 14:17].to(qpos)
        snv.set_field(state, 'physics/qpos', qpos)
        pool.update_state(state)
    else:
        # Env 0 takes a task whose goal is its start.
        info = olds[0].unwrapped.cur_task_info
        infos = [dict(info, task_name='reached', goal=info['init'])]
        infos += [info] * (N - 1)
        for old, row in zip(olds, infos, strict=True):
            old.reset(seed=0, options={'task_info': row})
        pool.reset(seed=0, options=[{'task_info': row} for row in infos])
    space = pool.action_space
    space.seed(0)
    live = np.ones(N, bool)
    terminations = 0
    for t in range(STEPS):
        action = space.sample()
        state = pool.env.get_state()
        for i in np.flatnonzero(live):
            _write_manipulation(olds[i], state, i)
        _, _, terminated, _, infos = pool.step(action)
        for i in np.flatnonzero(live):
            obs, reward, term, _, info = olds[i].step(action[i])
            error = np.abs(infos['observation'][i, 0] - obs).max()
            assert error < 1e-6, (t, i, error)
            assert infos['reward'][i, 0] == reward, (t, i)
            assert bool(terminated[i]) == bool(term), (t, i)
            assert bool(infos['success'][i, 0]) == bool(info['success'])
        terminations += int(terminated[live].sum())
        live &= ~terminated
    assert not live[0]
    assert terminations > 0
    pool.close()
    for old in olds:
        old.close()


def _old_frame(old, size):
    """The old env's frame of its current MuJoCo data. The old mazes draw
    with a new MuJoCo renderer on their model and data, because their
    OSMesa renderer can give damaged frames on the CPU."""
    raw = old.unwrapped
    if hasattr(raw, 'custom_camera'):
        renderer = mujoco.Renderer(raw.model, size, size)
        renderer.update_scene(raw.data, camera=raw.custom_camera)
        frame = renderer.render()[..., :3].copy()
        renderer.close()
        return frame
    previous = None
    for _ in range(6):
        frame = np.asarray(old.render())[..., :3].copy()
        if previous is not None and np.array_equal(previous, frame):
            return frame
        previous = frame
    pytest.fail('the old renderer gave no stable frame')


def _mse(a, b):
    return float(((np.asarray(a, float) - np.asarray(b, float)) ** 2).mean())


LOOK = {
    'cube.color': np.array([[0.9, 0.2, 0.1]]),
    'floor.color': np.array([[0.3, 0.3, 0.2], [0.5, 0.4, 0.3]]),
    'light.intensity': np.array([0.5]),
}


@pytest.mark.parametrize(
    ('env_id', 'kwargs', 'look', 'bound'),
    # Measured maxima: 2.45, 0.55, 2.45, 2.91 and 3.04.
    [
        ('swm/OGBCube-v0', {}, {}, 3.5),
        ('swm/OGBCube-v0', {'ob_type': 'pixels'}, {}, 1.0),
        ('swm/OGBCube-v0', {}, LOOK, 3.5),
        ('swm/OGBScene-v0', {}, {}, 4.0),
        ('swm/OGBMaze-v0', {'add_noise_to_goal': False}, {}, 4.5),
    ],
    ids=['Cube', 'Cube-pixels', 'Cube-look', 'Scene', 'PointMaze'],
)
def test_frames_against_the_old_env(env_id, kwargs, look, bound):
    """Raw frame MSE (0-255 scale) against the old env at the same
    States, over random steps."""
    pool = SnvPool(env_id, num_envs=1, **kwargs)
    old = OLD[env_id](**kwargs)
    new_options, old_options = {'task_id': 2}, {'task_id': 2}
    if look:
        new_options['variation_values'] = look
    old_values = dict(look)
    if env_id == 'swm/OGBCube-v0':
        old_values.update(OGBENCH_CUBE['variation_values'])
    if old_values:
        old_options['variation_values'] = old_values
    pool.reset(seed=0, options=new_options)
    old.reset(seed=0, options=old_options)
    space = pool.action_space
    space.seed(0)
    errors = []
    for t in range(16):
        if t:
            pool.step(space.sample())
        if t % 5:
            continue
        if env_id == 'swm/OGBMaze-v0':
            _write_maze(old, pool, 0)
        else:
            _write_manipulation(old, pool.env.get_state(), 0)
        frame = pool.frames([0])[0].cpu().numpy()
        reference = _old_frame(old, frame.shape[0])
        assert reference.shape == frame.shape
        errors.append(_mse(frame, reference))
    assert max(errors) < bound, errors
    pool.close()
    old.close()


def test_goal_frame_against_the_old_env():
    """The pixel goal (``target``) against the old renderer at the goal
    scene of the State. Both envs take the goal observation after two
    random steps from the goal, but the old env samples these steps from
    its unseeded action space, so its goal arm pose changes from run to
    run, and the old goal frame is not a fixed reference."""
    pool = SnvPool('swm/OGBCube-v0', num_envs=1, ob_type='pixels')
    old = CubeEnv(ob_type='pixels')
    _, infos = pool.reset(seed=0, options={'task_id': 2})
    _, info = old.reset(seed=0, options={'task_id': 2, **OGBENCH_CUBE})
    goal = np.asarray(infos['target'][0, 0])
    assert goal.shape == info['target'].shape
    state = pool.env.get_state()
    data = old.unwrapped._data
    for name in ('qpos', 'mocap_pos', 'mocap_quat'):
        value = _row(state, f'task/goal_scene/{name}', 0)
        getattr(data, name)[:] = value.reshape(getattr(data, name).shape)
    mujoco.mj_forward(old.unwrapped._model, data)
    # Measured 0.47 (rasterizer against MuJoCo OpenGL).
    error = _mse(goal, _old_frame(old, goal.shape[0]))
    assert error < 1.0, error
    pool.close()
    old.close()


@pytest.mark.parametrize(
    'kwargs',
    [
        {},
        {'loco_env_type': 'ant', 'maze_type': 'medium'},
        {'loco_env_type': 'humanoid', 'maze_type': 'medium'},
    ],
    ids=['point', 'ant', 'humanoid'],
)
def test_maze_same_state_rollout_matches_the_old_env(kwargs):
    """The point agent starts in the goal cell and goes to the goal, so the
    rollout reaches the goal and terminates. The ant starts from the state
    option at a moved position, and the ant and the humanoid take random
    actions."""
    pool = SnvPool(
        'swm/OGBMaze-v0', num_envs=N, add_noise_to_goal=False, **kwargs
    )
    _, infos = pool.reset(seed=0, options={'task_id': 2})
    goal = pool.state['task.goal_pos'].cpu().numpy()[:, :2]
    point = not kwargs
    qpos = qvel = None
    if point:
        qpos, qvel = goal + [1.5, 1.0], np.zeros((N, 2))
    elif kwargs['loco_env_type'] == 'ant':
        source = pool.source_info()
        qpos = source['qpos'].cpu().numpy() + np.pad([0.5, -0.5], (0, 13))
        qvel = source['qvel'].cpu().numpy()
    if qpos is not None:
        start = np.concatenate([qpos, qvel], 1)
        options = [{'task_id': 2, 'state': row} for row in start]
        _, infos = pool.reset(seed=0, options=options)
        np.testing.assert_allclose(pool.source_info()['qpos'].cpu(), qpos)
        np.testing.assert_allclose(pool.source_info()['qvel'].cpu(), qvel)
    olds = [MazeEnv(add_noise_to_goal=False, **kwargs) for _ in range(N)]
    for i, old in enumerate(olds):
        old.reset(seed=i, options={'task_id': 2})
        np.testing.assert_allclose(goal[i], old.unwrapped.cur_goal_xy)
    space = pool.action_space
    space.seed(0)
    terminations = 0
    for t in range(STEPS):
        if point:
            xy = infos['observation'][:, 0, :2]
            action = np.clip(0.5 * (goal - xy), -1, 1).astype(np.float32)
        else:
            action = space.sample()
        for i, old in enumerate(olds):
            _write_maze(old, pool, i)
        _, _, terminated, _, infos = pool.step(action)
        for i, old in enumerate(olds):
            obs, reward, term, _, info = old.step(action[i])
            error = np.abs(infos['observation'][i, 0] - obs).max()
            assert error < 1e-6, (t, i, error)
            assert infos['reward'][i, 0] == reward, (t, i)
            assert bool(terminated[i]) == bool(term), (t, i)
        terminations += int(terminated.sum())
    if point:
        assert terminations > 0
    pool.close()
    for old in olds:
        old.close()


def test_seeded_resets_repeat():
    a = SnvPool('swm/OGBCube-v0', num_envs=2)
    b = SnvPool('swm/OGBCube-v0', num_envs=2)
    _, x = a.reset(seed=4)
    _, y = b.reset(seed=4)
    np.testing.assert_array_equal(x['observation'], y['observation'])
    np.testing.assert_array_equal(x['target'], y['target'])
    a.close()
    b.close()


def test_arm_starts_at_the_swm_start_position():
    pool = SnvPool('swm/OGBCube-v0', num_envs=3)
    _, infos = pool.reset(seed=0)
    np.testing.assert_allclose(
        infos['proprio/effector_pos'][:, 0],
        np.tile([0.425, 0.0, 0.275], (3, 1)),
        atol=2e-2,
    )
    pool.reset(seed=0, options={'variation': ['agent']})
    start = pool.variation_values()['agent.ee_start_position']
    assert len(np.unique(start, axis=0)) == 3
    pool.close()


def test_reset_leaf_columns_keep_the_start_after_steps():
    world = _world('swm/OGBCube-v0', num_envs=2)
    world.set_policy(RandomPolicy(seed=0))
    world.reset(seed=0, options={'variation': ['cube', 'agent']})
    names = ['agent.ee_start_position']
    start = {k: world.infos[f'variation.{k}'][:, 0].copy() for k in names}
    for _ in range(5):
        world.infos = world.envs.step(world.policy.get_action(None))[-1]
    for k in names:
        np.testing.assert_array_equal(
            world.infos[f'variation.{k}'][:, 0], start[k]
        )
        np.testing.assert_array_equal(
            world.envs.variation_values()[k], start[k]
        )
    world.close()


def test_look_follows_the_swm_arguments():
    cases = [
        ({}, 1.0, 1.0),
        ({'visualize_info': False}, 1.0, 0.0),
        ({'ob_type': 'pixels'}, 0.0, 1.0),
        ({'ob_type': 'pixels', 'pixel_transparent_arm': False}, 1.0, 1.0),
    ]
    for kwargs, arm, target in cases:
        pool = SnvPool('swm/OGBCube-v0', num_envs=1, **kwargs)
        pool.reset(seed=0)
        np.testing.assert_allclose(_snv_leaf(pool, 'agent.opacity'), [[arm]])
        np.testing.assert_allclose(
            _snv_leaf(pool, 'target.opacity'), [[target]]
        )
        pool.close()


def test_scene_light_default_is_the_swm_default():
    pool = SnvPool('swm/OGBScene-v0', num_envs=2)
    pool.reset(seed=0)
    np.testing.assert_allclose(
        pool.variation_values()['light.intensity'], [[0.6], [0.6]], rtol=1e-6
    )
    assert pool.variation_space['light']['intensity'].value[0] == 0.6
    pool.close()


def test_init_value_sets_an_swm_leaf():
    pool = SnvPool(
        'swm/OGBScene-v0',
        num_envs=1,
        init_value={'light.intensity': [0.8]},
    )
    pool.reset(seed=0)
    np.testing.assert_allclose(
        pool.variation_values()['light.intensity'], [[0.8]], rtol=1e-6
    )
    pool.close()


def test_maze_wall_color_sets_the_walls():
    pool = SnvPool('swm/OGBMaze-v0', num_envs=2, image_shape=(32, 32))
    pool.reset(
        seed=0, options={'variation_values': {'wall.color': [1.0, 0.0, 0.0]}}
    )
    values = pool.variation_values()
    np.testing.assert_allclose(values['wall.color'], [[1, 0, 0]] * 2)
    np.testing.assert_allclose(_snv_leaf(pool, 'walls.color'), [[1, 0, 0]] * 2)
    pool.close()


@pytest.mark.parametrize('env_id', IDS)
@pytest.mark.parametrize('names', [['all'], ['floor'], ['light.intensity']])
def test_sampled_variation(env_id, names):
    world = _world(env_id, num_envs=3)
    world.set_policy(RandomPolicy(seed=0))
    world.reset(seed=0, options={'variation': names})
    space = world.envs.variation_space
    values = world.envs.variation_values()
    leaves = [
        n
        for n in space.names()
        if (names == ['all'] or n == names[0] or n.startswith(names[0] + '.'))
        and (env_id == 'swm/OGBMaze-v0' or n not in UNMAPPED_LEAVES)
    ]
    assert leaves
    for name in leaves:
        leaf = swm.utils.get_in(space, name.split('.'))
        column = world.infos[f'variation.{name}'][:, 0]
        np.testing.assert_array_equal(column, values[name])
        assert column.dtype == np.dtype(
            np.int64 if hasattr(leaf, 'n') else leaf.dtype
        )
        if not hasattr(leaf, 'n'):
            assert (values[name] >= leaf.low - 1e-6).all(), name
            assert (values[name] <= leaf.high + 1e-6).all(), name
    world.close()


@pytest.mark.parametrize('env_id', ['swm/OGBCube-v0', 'swm/OGBScene-v0'])
def test_unmapped_cube_leaves_are_refused(env_id):
    """stable-envs does not read the cube start and goal leaves yet, so
    they cannot be set or drawn, and the defaults do not draw them."""
    world = _world(env_id, num_envs=2)
    world.set_policy(RandomPolicy(seed=0))
    name = 'cube.start_position'
    leaf = swm.utils.get_in(world.envs.variation_space, name.split('.'))
    with pytest.raises(NotImplementedError, match=name):
        world.reset(seed=0, options={'variation': [name]})
    with pytest.raises(NotImplementedError, match='cube.goal_yaw'):
        world.reset(
            seed=0, options={'variation_values': {'cube.goal_yaw': [1.0]}}
        )
    with pytest.raises(NotImplementedError, match=name):
        SnvPool(env_id, num_envs=1, init_value={name: [[0.4, 0.1]]})
    for names in (['all'], ['cube']):
        world.reset(seed=0, options={'variation': names})
        assert not any(
            f'variation.{k}' in world.infos for k in UNMAPPED_LEAVES
        )
    world.reset(seed=1)
    np.testing.assert_allclose(
        world.envs.variation_values()[name], [leaf.init_value] * 2
    )
    world.close()


def test_maze_state_option_sets_the_state():
    pool = SnvPool('swm/OGBMaze-v0', num_envs=2)
    state = np.array([3.0, 4.0, 0.5, -0.5])
    _, infos = pool.reset(seed=0, options={'state': state})
    np.testing.assert_allclose(infos['observation'][:, 0], [[3, 4]] * 2)
    rows = np.array([[3.0, 4.0, 0.0, 0.0], [5.0, 6.0, 0.0, 0.0]])
    _, infos = pool.reset(seed=0, options=[{'state': r} for r in rows])
    np.testing.assert_allclose(infos['observation'][:, 0], rows[:, :2])
    env = gym.make('swm/OGBMaze-v0', loco_env_type='ant', maze_type='medium')
    with pytest.raises(ValueError, match='shape'):
        env.reset(options={'state': state})
    env.close()
    pool.close()


def _old_start(env_id, seed=0):
    """The qpos and qvel of an old env after a seeded reset."""
    old = OLD[env_id]()
    options = {'task_id': 2}
    if env_id == 'swm/OGBCube-v0':
        options.update(OGBENCH_CUBE)
    old.reset(seed=seed, options=options)
    raw = old.unwrapped
    state = np.concatenate([raw._data.qpos, raw._data.qvel]).copy()
    buttons = (
        np.asarray(raw._cur_button_states).copy()
        if env_id == 'swm/OGBScene-v0'
        else None
    )
    return old, state, buttons


def _zero_warmstart(pool, old=None):
    state = pool.env.get_state()
    for name in pool.env.state_solver_caches:
        value = snv.get_field(state, name)
        snv.set_field(state, name, torch.zeros_like(value))
    pool.update_state(state)
    if old is not None:
        old.unwrapped._data.qacc_warmstart[:] = 0


@pytest.mark.parametrize('env_id', ['swm/OGBCube-v0', 'swm/OGBScene-v0'])
def test_state_option_starts_at_the_old_state(env_id):
    old, state, buttons = _old_start(env_id)
    options = {'task_id': 2, 'state': state}
    if buttons is not None:
        options['button_states'] = buttons
    pool = SnvPool(env_id, num_envs=2)
    _, infos = pool.reset(seed=0, options=options)
    nq = old.unwrapped._model.nq
    np.testing.assert_allclose(infos['qpos'][:, 0], [state[:nq]] * 2)
    _zero_warmstart(pool, old)
    action = np.full((2, 5), 0.3, np.float32)
    _, _, _, _, infos = pool.step(action)
    obs = old.step(action[0])[0]
    np.testing.assert_allclose(infos['observation'][0, 0], obs, atol=1e-6)
    pool.close()
    old.close()


def test_scene_state_option_needs_the_button_states():
    pool = SnvPool('swm/OGBScene-v0', num_envs=1)
    with pytest.raises(ValueError, match='button_states'):
        pool.reset(seed=0, options={'state': np.zeros(49)})
    pool.close()


def test_pixel_observation_is_the_frame():
    pool = SnvPool(
        'swm/OGBCube-v0', num_envs=2, image_shape=(32, 32), ob_type='pixels'
    )
    _, infos = pool.reset(seed=0)
    frames = pool.env.render().numpy()
    assert infos['observation'].shape == (2, 1, 224, 224, 3)
    np.testing.assert_array_equal(infos['observation'][:, 0], frames)
    state = pool.env.get_state()
    goal = pool.env.render(pool.env.goal_render_state(state)).numpy()
    np.testing.assert_array_equal(infos['target'][:, 0], goal)
    _, _, _, _, infos = pool.step(np.zeros((2, 5), np.float32))
    np.testing.assert_array_equal(
        infos['observation'][:, 0], pool.env.render().numpy()
    )
    np.testing.assert_array_equal(infos['target'][:, 0], goal)
    before = infos['observation'][:, 0].copy()
    _, infos = pool.reset(seed=[None, 5], mask=np.array([False, True]))
    np.testing.assert_array_equal(infos['observation'][0, 0], before[0])
    np.testing.assert_array_equal(
        infos['observation'][1, 0], pool.env.render().numpy()[1]
    )
    np.testing.assert_array_equal(infos['target'][0, 0], goal[0])
    before = infos['observation'][:, 0].copy()
    action = np.full((2, 5), 0.5, np.float32)
    _, _, _, _, infos = pool.step(action, mask=np.array([True, False]))
    np.testing.assert_array_equal(infos['observation'][1, 0], before[1])
    np.testing.assert_array_equal(
        infos['observation'][0, 0], pool.env.render().numpy()[0]
    )
    pool.close()


def test_scene_draws_at_200_and_square_sizes():
    pool = SnvPool('swm/OGBScene-v0', num_envs=1, image_shape=(32, 32))
    assert pool.env.frame_spec.shape == (200, 200, 3)
    pool.close()
    pool = SnvPool(
        'swm/OGBCube-v0', num_envs=1, image_shape=(32, 32), height=96, width=96
    )
    assert pool.env.frame_spec.shape == (96, 96, 3)
    pool.close()


def test_data_collection_target_is_zero_and_task_names():
    pool = SnvPool('swm/OGBCube-v0', num_envs=2, mode='data_collection')
    _, infos = pool.reset(seed=0)
    assert (infos['target'] == 0).all()
    assert infos['privileged/target_task'] == [['cube'], ['cube']]
    pool.close()


def test_set_new_target_moves_the_target():
    pool = SnvPool('swm/OGBCube-v0', num_envs=2, mode='data_collection')
    _, infos = pool.reset(seed=0)
    before = infos['privileged/target_block_pos'][:, 0].copy()
    cols = set_new_target(pool, [1])
    after = cols['privileged/target_block_pos']
    np.testing.assert_array_equal(after[0], before[0])
    assert not np.array_equal(after[1], before[1])
    np.testing.assert_array_equal(
        pool._infos['privileged/target_block_pos'][:, 0], after
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        raw = pool.envs[0].unwrapped
        obs, info = raw.set_new_target()
        assert raw._env_type == 'single'
        np.testing.assert_allclose(
            raw._arm_sampling_bounds[0], [0.25, -0.35, 0.2]
        )
    assert obs.shape == (28,) and info['env_name'] == 'Cube'
    assert not np.array_equal(info['privileged/target_block_pos'], after[0])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        raw = pool.envs[0].unwrapped
        with pytest.raises(NotImplementedError, match='state option'):
            raw.set_state(np.zeros(21), np.zeros(20))
        with pytest.raises(NotImplementedError, match='dataset'):
            raw.set_target_pos(0, np.zeros(3))
    pool.close()
    pool = SnvPool('swm/OGBCube-v0', num_envs=1)
    pool.reset(seed=0)
    with pytest.raises(ValueError, match='data_collection'):
        set_new_target(pool, [0])
    pool.close()


@pytest.mark.parametrize(
    ('env_id', 'kwargs', 'match'),
    [
        ('swm/OGBCube-v0', {'env_type': 'double'}, 'env_type'),
        ('swm/OGBCube-v0', {'multiview': True}, 'multiview'),
        ('swm/OGBMaze-v0', {'maze_type': 'arena'}, 'arena'),
        ('swm/OGBMaze-v0', {'maze_unit': 2.0}, 'maze_unit'),
        ('swm/OGBMaze-v0', {'maze_height': 1.0}, 'maze_height'),
        ('swm/OGBMaze-v0', {'physics_timestep': 0.002}, 'physics_timestep'),
        ('swm/OGBMaze-v0', {'control_timestep': 0.05}, 'control_timestep'),
        ('swm/OGBMaze-v0', {'mode': 'task'}, 'mode'),
        ('swm/OGBMaze-v0', {'maze_env_type': 'ball'}, 'ball'),
        (
            'swm/OGBMaze-v0',
            {'loco_env_type': 'humanoid', 'maze_type': 'teleport'},
            'teleport',
        ),
        ('swm/OGBCube-v0', {'height': 64, 'width': 32}, 'square'),
        ('swm/OGBCube-v0', {'render_mode': 'human'}, 'rgb_array'),
    ],
)
def test_unsupported_settings_raise(env_id, kwargs, match):
    with pytest.raises(NotImplementedError, match=match):
        SnvPool(env_id, num_envs=1, **kwargs)


@pytest.mark.parametrize(
    ('env_id', 'kwargs'),
    [
        ('swm/OGBScene-v0', {'env_type': 'single'}),
        ('swm/OGBCube-v0', {'ob_type': 'state'}),
        ('swm/OGBScene-v0', {'ob_type': 'state'}),
        ('swm/OGBMaze-v0', {'ob_type': 'state'}),
        ('swm/OGBMaze-v0', {'use_oracle_rep': True}),
        ('swm/OGBMaze-v0', {'maze_unit': 4.0, 'maze_height': 0.5}),
    ],
)
def test_settings_without_effect_are_accepted(env_id, kwargs):
    """Settings that had no effect in the SWM envs still work; an
    ``ob_type`` other than ``'pixels'`` gives the state observation."""
    space = RECORDS[env_id].observation_space
    env = gym.make(env_id, **kwargs)
    obs, _ = env.reset(seed=0)
    assert env.observation_space == space and obs.shape == space.shape
    env.step(env.action_space.sample())
    env.close()


@pytest.mark.parametrize(
    ('loco', 'maze'),
    [('point', 'teleport'), ('ant', 'giant'), ('humanoid', 'large')],
)
def test_maze_cells(loco, maze):
    pool = SnvPool(
        'swm/OGBMaze-v0', num_envs=1, loco_env_type=loco, maze_type=maze
    )
    assert pool.cls == f'{loco.capitalize()}Maze{maze.capitalize()}Navigate'
    _, infos = pool.reset(seed=0)
    assert pool.single_observation_space.contains(infos['observation'][0, 0])
    assert infos['env_name'][0][0] == f'{loco.capitalize()}Maze'
    pool.close()


def test_partial_reset_starts_the_seeded_episode():
    pool = SnvPool('swm/OGBCube-v0', num_envs=3)
    _, infos = pool.reset(seed=10)
    before = infos['observation'].copy()
    _, infos = pool.reset(seed=[None, 21, None], mask=np.array([0, 1, 0]))
    np.testing.assert_array_equal(infos['observation'][[0, 2]], before[[0, 2]])
    fresh = SnvPool('swm/OGBCube-v0', num_envs=3)
    _, ref = fresh.reset(seed=20)
    np.testing.assert_array_equal(
        infos['observation'][1], ref['observation'][1]
    )
    pool.close()
    fresh.close()


def test_collect_round_trip(tmp_path):
    world = swm.World(
        'swm/OGBCube-v0',
        num_envs=2,
        image_shape=(32, 32),
        max_episode_steps=20,
        mode='data_collection',
    )
    world.set_policy(OGBenchExpert(seed=0))
    world.collect(tmp_path / 'cube.lance', episodes=2, seed=0, progress=False)
    world.close()
    ds = swm.data.load_dataset(str(tmp_path / 'cube.lance'))
    ep = ds.load_episode(0)
    assert tuple(ep['pixels'].shape[1:]) == (3, 32, 32)
    assert tuple(ep['observation'].shape[1:]) == (28,)


@pytest.mark.parametrize('env_id', ['swm/OGBCube-v0', 'swm/OGBScene-v0'])
@pytest.mark.parametrize('policy_type', ['markov_oracle', 'plan_oracle'])
def test_ogbench_expert_gives_the_old_actions(env_id, policy_type):
    """The new expert drives one pool; the old expert (through
    ``env.envs[i].unwrapped``) drives a second pool from the same seed."""
    worlds = [
        swm.World(
            env_id, num_envs=3, image_shape=(8, 8), mode='data_collection'
        )
        for _ in range(2)
    ]
    new = OGBenchExpert(policy_type=policy_type, seed=1)
    old = LegacyOGBenchExpert(policy_type=policy_type, seed=1)
    new.set_env(worlds[0].envs)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        old.set_env(worlds[1].envs)
    infos = [w.envs.reset(seed=0)[1] for w in worlds]
    for t in range(120):
        np.random.seed(t)
        action = new.get_action(infos[0])
        np.random.seed(t)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            expected = old.get_action(infos[1])
        np.testing.assert_array_equal(action, expected, err_msg=str(t))
        infos = [w.envs.step(action)[-1] for w in worlds]
    for w in worlds:
        w.close()


def test_expert_makes_one_source_info_call_per_target_switch():
    """A step makes one ``source_info`` call; ``get_action`` makes one more
    when some envs get new targets, whatever their number."""
    pool = SnvPool('swm/OGBCube-v0', num_envs=4, mode='data_collection')
    policy = OGBenchExpert(seed=0)
    policy.set_env(pool)
    _, infos = pool.reset(seed=0)
    count = _Count(pool.env.source_info)
    pool.env.source_info = count
    switches = 0
    for _ in range(STEPS):
        before = len(count.calls)
        action = policy.get_action(infos)
        switched = len(count.calls) - before
        assert switched in (0, 1)
        switches += switched
        before = len(count.calls)
        infos = pool.step(action)[-1]
        assert len(count.calls) - before == 1
    assert switches > 0
    pool.close()


def _cube_rows(seeds, offsets):
    """Dataset rows of old Cube envs: the start state of each seed, and a
    goal that is the start cube position plus an offset."""
    rows = []
    for seed, offset in zip(seeds, offsets, strict=True):
        old = CubeEnv()
        _, info = old.reset(seed=seed, options={'task_id': 2, **OGBENCH_CUBE})
        raw = old.unwrapped
        block = np.asarray(info['privileged/block_0_pos'], np.float64)
        rows.append(
            {
                'qpos': raw._data.qpos.copy(),
                'qvel': raw._data.qvel.copy(),
                'privileged/block_0_pos': block,
                'privileged/block_0_quat': np.asarray(
                    info['privileged/block_0_quat'], np.float64
                ),
                'goal': block + np.asarray(offset),
            }
        )
        old.close()
    return rows


class _CubeDataset:
    """Episodes of 4 steps with the columns of an OGBench Cube dataset."""

    column_names = [
        'pixels',
        'qpos',
        'qvel',
        'privileged_block_0_pos',
        'privileged_block_0_quat',
        'action',
    ]

    def __init__(self, rows):
        self.rows = rows

    def load_chunk(self, episodes, start, end):
        out = []
        for e, s0, s1 in zip(episodes, start, end, strict=True):
            n = int(s1) - int(s0)
            row = self.rows[int(e)]
            block = np.tile(row['privileged/block_0_pos'], (n, 1))
            block[-1] = row['goal']
            out.append(
                {
                    'pixels': torch.zeros(n, 3, 16, 16, dtype=torch.uint8),
                    'qpos': np.tile(row['qpos'], (n, 1)),
                    'qvel': np.tile(row['qvel'], (n, 1)),
                    'privileged_block_0_pos': block,
                    'privileged_block_0_quat': np.tile(
                        row['privileged/block_0_quat'], (n, 1)
                    ),
                    'action': np.zeros((n, 5), np.float32),
                }
            )
        return out


def test_dataset_options_start_like_the_eval_callables():
    """Each env starts as ``set_state`` and ``set_target_pos`` of
    ``scripts/plan/config/cube.yaml`` start the old env."""
    offsets = [(0, 0, 0), (0.15, 0, 0), (0, 0, 0)]
    rows = _cube_rows([3, 4, 5], offsets)
    pool = SnvPool('swm/OGBCube-v0', num_envs=3)
    goal_rows = [{'goal_privileged/block_0_pos': r['goal']} for r in rows]
    # The callables read qpos and qvel only from the start row.
    starts = [{'qpos': r['qpos'], 'qvel': r['qvel']} for r in rows]
    options = [
        pool.adapter.dataset_options(r, g)
        for r, g in zip(starts, goal_rows, strict=True)
    ]
    for option, row in zip(options, rows, strict=True):
        np.testing.assert_array_equal(
            option['task_info']['init_xyzs'][0], row['privileged/block_0_pos']
        )
    _, infos = pool.reset(seed=0, options=options)
    np.testing.assert_allclose(
        infos['qpos'][:, 0], np.stack([r['qpos'] for r in rows])
    )
    _zero_warmstart(pool)
    action = np.full((3, 5), 0.2, np.float32)
    _, _, _, _, infos = pool.step(action)
    for i, row in enumerate(rows):
        old = CubeEnv()
        old.reset(seed=0, options=OGBENCH_CUBE)
        old.set_state(row['qpos'], row['qvel'])
        old.set_target_pos(0, row['goal'], row['privileged/block_0_quat'])
        old.unwrapped._data.qacc_warmstart[:] = 0
        obs, reward, _, _, info = old.step(action[i])
        np.testing.assert_allclose(infos['observation'][i, 0], obs, atol=1e-6)
        assert bool(infos['success'][i, 0]) == bool(info['success'])
        old.close()
    np.testing.assert_array_equal(infos['success'][:, 0], [True, False, True])
    pool.close()


def test_dataset_evaluation_with_several_envs():
    rows = _cube_rows([3, 4, 5], [(0, 0, 0), (0.15, 0, 0), (0, 0, 0)])
    world = swm.World(
        'swm/OGBCube-v0', num_envs=3, image_shape=(16, 16), max_episode_steps=4
    )
    world.set_policy(RandomPolicy(seed=0))
    seen = {}
    reset = world.reset

    def spy(seed=None, options=None):
        reset(seed=seed, options=options)
        seen['qpos'] = world.infos['qpos'][:, 0].copy()

    world.reset = spy
    episodes = [2, 0, 1]
    results = world.evaluate(
        dataset=_CubeDataset(rows),
        episodes_idx=episodes,
        start_steps=[0, 1, 0],
        goal_offset=2,
        eval_budget=2,
    )
    np.testing.assert_allclose(
        seen['qpos'], np.stack([rows[e]['qpos'] for e in episodes])
    )
    np.testing.assert_array_equal(
        results['episode_successes'], [True, True, False]
    )
    world.close()


def test_dataset_options_refuse_reward_task_id():
    """The goal of ``reward_task_id`` would replace the dataset goal."""
    rows = _cube_rows([3], [(0, 0, 0)])
    pool = SnvPool('swm/OGBCube-v0', num_envs=1, reward_task_id=2)
    goal = {'goal_privileged/block_0_pos': rows[0]['goal']}
    with pytest.raises(ValueError, match='reward_task_id'):
        pool.adapter.dataset_options(rows[0], goal)
    pool.close()


@pytest.mark.parametrize('env_id', ['swm/OGBScene-v0', 'swm/OGBMaze-v0'])
def test_dataset_evaluation_of_scene_and_maze_raises(env_id):
    pool = SnvPool(env_id, num_envs=1)
    with pytest.raises(NotImplementedError, match='W8'):
        pool.adapter.dataset_options({}, {})
    pool.close()


def test_old_import_paths():
    from stable_worldmodel.envs.ogbench import (
        cube_env,
        expert_policy,
        maze_env,
        scene_env,
    )

    for module in (cube_env, scene_env, maze_env, expert_policy):
        with pytest.warns(DeprecationWarning, match='deprecated'):
            importlib.reload(module)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        from stable_worldmodel.envs.ogbench import CubeEnv as Cube
        from stable_worldmodel.envs.ogbench import ExpertPolicy

    assert ExpertPolicy is OGBenchExpert
    env = Cube(ob_type='pixels')
    assert isinstance(env, SnvEnv)
    assert env.observation_space.shape == (224, 224, 3)
    env.close()


# The generic checks of tests/test_snv_core.py, for the OGBench ids.


class _Count:
    def __init__(self, fn):
        self.fn, self.calls = fn, []

    def __call__(self, *args, **kwargs):
        self.calls.append(args)
        return self.fn(*args, **kwargs)


@pytest.mark.parametrize('env_id', IDS)
def test_device_defaults_to_cpu(env_id):
    pool = SnvPool(env_id, num_envs=1)
    assert pool.env.device.type == 'cpu'
    pool.close()


@pytest.mark.parametrize('env_id', IDS)
def test_render_time_column(env_id):
    pool = SnvPool(env_id, num_envs=3, image_shape=(16, 16))
    _, infos = pool.reset(seed=0)
    assert infos['render_time'].shape == (3, 1)
    assert (infos['render_time'] > 0).all()
    pool.close()
    pool = SnvPool(env_id, num_envs=3)
    _, infos = pool.reset(seed=0)
    assert 'render_time' not in infos
    pool.close()


@pytest.mark.parametrize('env_id', IDS)
def test_one_source_info_call_per_step(env_id):
    pool = SnvPool(env_id, num_envs=2, image_shape=(8, 8))
    count = _Count(pool.env.source_info)
    pool.env.source_info = count
    pool.reset(seed=0)
    assert len(count.calls) == 1
    space = pool.action_space
    for n in range(2, 5):
        pool.step(space.sample())
        assert len(count.calls) == n
    pool.close()
    env = gym.make(env_id)
    pool = env.unwrapped._pool
    count = _Count(pool.env.source_info)
    pool.env.source_info = count
    env.reset(seed=0)
    env.step(env.action_space.sample())
    assert len(count.calls) == 2
    env.close()


@pytest.mark.parametrize(
    ('env_id', 'kwargs'),
    [
        ('swm/OGBCube-v0', {}),
        ('swm/OGBCube-v0', {'ob_type': 'pixels'}),
        ('swm/OGBScene-v0', {}),
        ('swm/OGBMaze-v0', {}),
    ],
)
def test_partial_reset_draws_only_the_reset_rows(env_id, kwargs):
    pool = SnvPool(env_id, num_envs=3, image_shape=(16, 16), **kwargs)
    pool.reset(seed=0, options={'variation': ['all']})
    pool.step(pool.action_space.sample())
    count = _Count(pool.env.render)
    pool.env.render = count
    _, infos = pool.reset(
        seed=[None, 7, None],
        options={'variation': ['all']},
        mask=np.array([0, 1, 0]),
    )
    drawn = [
        len(args[0]) if torch.is_tensor(args[0]) else args[0].batch_size[0]
        for args in count.calls
        if args
    ]
    assert drawn and set(drawn) == {1}
    pool.env.render = count.fn
    want = pool._resize(pool.env.render()[1:2]).numpy()
    np.testing.assert_array_equal(infos['pixels'][1:2, 0], want)
    pool.close()


@pytest.mark.parametrize('env_id', IDS)
def test_ids_follow_the_seed(env_id):
    ids = []
    for _ in range(2):
        pool = SnvPool(env_id, num_envs=3)
        _, infos = pool.reset(seed=11)
        ids.append(infos['id'][:, 0].copy())
        pool.close()
    np.testing.assert_array_equal(*ids)
    assert len(set(ids[0].tolist())) == 3
