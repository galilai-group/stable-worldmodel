"""OGBench ids on stable-envs against the SWM envs they replace.

The old envs (``legacy/ogbench_*.py``) step OGBench, so they are the
reference for observations, rewards, info columns and variation spaces.
"""

import warnings
from importlib.metadata import version

import gymnasium as gym
import numpy as np
import pytest
import torch

pytest.importorskip('ogbench')
pytest.importorskip('dm_control')
# stable-envs' Cube and Scene need the MuJoCo of the ogbench extra.
if version('mujoco') != '3.17.0':
    pytest.skip('needs the ogbench extra', allow_module_level=True)

import stable_worldmodel as swm  # noqa: E402
from stable_worldmodel.envs.snv import RECORDS  # noqa: E402
from stable_worldmodel.policy import RandomPolicy  # noqa: E402
from stable_worldmodel.world import EnvPool, SnvPool  # noqa: E402

from .legacy.ogbench_cube import CubeEnv  # noqa: E402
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
    ('swm/OGBScene-v0', {'mode': 'data_collection'}),
    ('swm/OGBMaze-v0', {}),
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
# stable-envs' maze State has no previous position or velocity.
MAZE_MISSING = {'prev_qpos', 'prev_qvel'}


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
    old_keys = set(old.infos) - {'render_time'}
    assert set(new.infos) == old_keys
    for key in old_keys:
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
    missing = MAZE_MISSING if env_id == 'swm/OGBMaze-v0' else set()
    assert set(new) == set(ref) - missing
    for key, value in ref.items():
        if key in missing:
            continue
        assert _kind(new[key]) == _kind(value), key
        if isinstance(value, np.ndarray):
            assert new[key].dtype == value.dtype, key
            assert new[key].shape == value.shape, key


@pytest.mark.xfail(
    strict=True,
    reason="stable-envs' maze State and source_info have no prev_qpos",
)
def test_maze_step_info_has_prev_qpos():
    env = gym.make('swm/OGBMaze-v0')
    env.reset(seed=0)
    info = env.step(env.action_space.sample())[-1]
    env.close()
    assert 'prev_qpos' in info


@pytest.mark.xfail(
    strict=True,
    reason="stable-envs' maze State and source_info have no prev_qvel",
)
def test_maze_step_info_has_prev_qvel():
    env = gym.make('swm/OGBMaze-v0')
    env.reset(seed=0)
    info = env.step(env.action_space.sample())[-1]
    env.close()
    assert 'prev_qvel' in info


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
    old_space.reset()
    assert sorted(new_space.names()) == sorted(old_space.names())
    for name in old_space.names():
        a = swm.utils.get_in(new_space, name.split('.'))
        b = swm.utils.get_in(old_space, name.split('.'))
        assert type(a).__name__ == type(b).__name__, name
        if hasattr(b, 'n'):
            assert (a.n, a.value) == (b.n, b.value), name
            continue
        np.testing.assert_allclose(a.low, b.low, err_msg=name)
        np.testing.assert_allclose(a.high, b.high, err_msg=name)
        np.testing.assert_allclose(a.value, b.value, rtol=1e-6, err_msg=name)
    pool.close()
    old.close()


def _start(env_id, num_envs, **kwargs):
    """A new and an old pool, reset from the same old state and task."""
    options = {'task_id': 2}
    old = _world(_old_id(env_id), num_envs=num_envs, **kwargs)
    old.envs.reset(seed=0, options=options)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        raw = old.envs.envs[0].unwrapped
        model = raw.model if hasattr(raw, 'model') else raw._model
        data = raw.data if hasattr(raw, 'data') else raw._data
    state = np.concatenate([data.qpos, data.qvel]).copy()
    assert state.shape == (model.nq + model.nv,)
    options = {**options, 'state': state}
    if env_id == 'swm/OGBScene-v0':
        options['button_states'] = np.asarray(raw._cur_button_states)
    new = _world(env_id, num_envs=num_envs, **kwargs)
    _, infos = new.envs.reset(seed=0, options=options)
    old_options = {k: v for k, v in options.items() if k != 'button_states'}
    if env_id == 'swm/OGBScene-v0':
        # SWM's Scene set_state needs the button states as keywords.
        old_options.pop('state')
    _, old_infos = old.envs.reset(seed=0, options=old_options)
    if env_id == 'swm/OGBScene-v0':
        for env in old.envs.envs:
            env.unwrapped.set_state(
                state[: model.nq],
                state[model.nq :],
                **{
                    f'button_state_{i}': int(s)
                    for i, s in enumerate(options['button_states'])
                },
            )
            env.unwrapped.pre_step()
            env.unwrapped.post_step()
    # Both sides start the solver from zero; the state option does not set
    # the warm start of MuJoCo's contact solver.
    import stable_envs as snv

    current = new.envs.env.get_state()
    for name in new.envs.env.state_solver_caches:
        value = snv.get_field(current, name)
        snv.set_field(current, name, torch.zeros_like(value))
    new.envs.env.set_state(current)
    new.envs._set_state(new.envs.env.get_state())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for env in old.envs.envs:
            raw = env.unwrapped
            (raw.data if hasattr(raw, 'data') else raw._data).qacc_warmstart[
                :
            ] = 0
    return new, old, infos, old_infos


@pytest.mark.parametrize(
    ('env_id', 'kwargs'),
    [
        ('swm/OGBCube-v0', {}),
        ('swm/OGBScene-v0', {}),
        ('swm/OGBMaze-v0', {'add_noise_to_goal': False}),
        (
            'swm/OGBMaze-v0',
            {
                'add_noise_to_goal': False,
                'loco_env_type': 'ant',
                'maze_type': 'medium',
            },
        ),
    ],
)
def test_rollouts_from_one_state_match_the_old_env(env_id, kwargs):
    new, old, infos, old_infos = _start(env_id, 2, **kwargs)
    if env_id != 'swm/OGBScene-v0':
        np.testing.assert_allclose(
            infos['observation'], old_infos['observation'], atol=1e-9
        )
    space = new.envs.action_space
    space.seed(3)
    for t in range(40):
        action = space.sample()
        _, reward, term, _, infos = new.envs.step(action)
        _, old_reward, old_term, _, old_infos = old.envs.step(action)
        np.testing.assert_allclose(
            infos['observation'],
            old_infos['observation'],
            atol=1e-6,
            err_msg=str(t),
        )
        np.testing.assert_array_equal(reward, old_reward, err_msg=str(t))
        np.testing.assert_array_equal(term, old_term, err_msg=str(t))
        if 'success' in old_infos:
            np.testing.assert_array_equal(
                infos['success'], old_infos['success']
            )
    new.close()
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
    _, infos = pool.reset(seed=0, options={'variation': ['agent']})
    start = pool.variation_values()['agent.ee_start_position']
    assert len(np.unique(start, axis=0)) == 3
    pool.close()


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
        s = pool.state
        np.testing.assert_allclose(s['agent.opacity'].numpy(), [[arm]])
        np.testing.assert_allclose(s['target.opacity'].numpy(), [[target]])
        pool.close()


def test_scene_light_default_is_the_swm_default():
    pool = SnvPool('swm/OGBScene-v0', num_envs=2)
    pool.reset(seed=0)
    np.testing.assert_allclose(
        pool.variation_values()['light.intensity'], [[0.6], [0.6]], rtol=1e-6
    )
    assert pool.variation_space['light']['intensity'].value[0] == 0.6
    pool.close()


def test_maze_wall_color_sets_the_walls():
    pool = SnvPool('swm/OGBMaze-v0', num_envs=2, image_shape=(32, 32))
    _, infos = pool.reset(
        seed=0, options={'variation_values': {'wall.color': [1.0, 0.0, 0.0]}}
    )
    values = pool.variation_values()
    np.testing.assert_allclose(values['wall.color'], [[1, 0, 0]] * 2)
    np.testing.assert_allclose(values['walls.color'], [[1, 0, 0]] * 2)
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
        if names == ['all'] or n == names[0] or n.startswith(names[0] + '.')
    ]
    assert leaves
    for name in leaves:
        leaf = swm.utils.get_in(space, name.split('.'))
        np.testing.assert_array_equal(
            world.infos[f'variation.{name}'][:, 0], values[name]
        )
        if not hasattr(leaf, 'n'):
            assert (values[name] >= leaf.low - 1e-6).all(), name
            assert (values[name] <= leaf.high + 1e-6).all(), name
    world.close()


def test_maze_state_option_sets_the_state():
    pool = SnvPool('swm/OGBMaze-v0', num_envs=2)
    state = np.array([3.0, 4.0, 0.5, -0.5])
    _, infos = pool.reset(seed=0, options={'state': state})
    np.testing.assert_allclose(infos['observation'][:, 0], [[3, 4]] * 2)
    env = gym.make('swm/OGBMaze-v0', loco_env_type='ant', maze_type='medium')
    with pytest.raises(ValueError, match='shape'):
        env.reset(options={'state': state})
    env.close()
    pool.close()


def test_cube_state_option_sets_the_state():
    new, old, infos, old_infos = _start('swm/OGBCube-v0', 1)
    np.testing.assert_allclose(infos['qpos'], old_infos['qpos'], atol=1e-12)
    new.close()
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
    goal = pool.env.render(pool.env.goal_render_state(pool._state)).numpy()
    np.testing.assert_array_equal(infos['target'][:, 0], goal)
    pool.step(np.zeros((2, 5), np.float32))
    np.testing.assert_array_equal(
        pool._infos['observation'][:, 0], pool.env.render().numpy()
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


def test_set_task_moves_the_target():
    pool = SnvPool('swm/OGBCube-v0', num_envs=2, mode='data_collection')
    _, infos = pool.reset(seed=0)
    before = infos['privileged/target_block_pos'][:, 0].copy()
    cols = pool.set_task([1])
    after = cols['privileged/target_block_pos']
    np.testing.assert_array_equal(after[0], before[0])
    assert not np.array_equal(after[1], before[1])
    pool.close()
    pool = SnvPool('swm/OGBCube-v0', num_envs=1)
    pool.reset(seed=0)
    with pytest.raises(ValueError, match='data_collection'):
        pool.set_task([0])
    pool.close()


@pytest.mark.parametrize(
    ('env_id', 'kwargs', 'match'),
    [
        ('swm/OGBCube-v0', {'env_type': 'double'}, 'env_type'),
        ('swm/OGBCube-v0', {'multiview': True}, 'multiview'),
        ('swm/OGBScene-v0', {'env_type': 'triple'}, 'env_type'),
        ('swm/OGBMaze-v0', {'maze_type': 'arena'}, 'arena'),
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
    ('loco', 'maze'),
    [('point', 'teleport'), ('ant', 'giant'), ('humanoid', 'large')],
)
def test_maze_cells(loco, maze):
    pool = SnvPool(
        'swm/OGBMaze-v0', num_envs=1, loco_env_type=loco, maze_type=maze
    )
    assert (
        pool.record.cls
        == f'{loco.capitalize()}Maze{maze.capitalize()}Navigate'
    )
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
    from stable_worldmodel.policy import OGBenchExpert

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
