"""The core of the ids that run on stable-envs: Record, Adapter,
VariationMap and the generic parts of SnvPool."""

import warnings

import gymnasium as gym
import numpy as np
import pytest
import stable_envs as snv
import torch

import stable_worldmodel as swm
from stable_worldmodel import spaces as swm_spaces
from stable_worldmodel.envs.snv import (
    RECORDS,
    W8,
    Adapter,
    Leaf,
    Native,
    Record,
    Renamed,
    SwmHeld,
)
from stable_worldmodel.envs.snv.nav import TWO_ROOM
from stable_worldmodel.policy import RandomPolicy, TwoRoomExpert
from stable_worldmodel.world import SnvPool
from stable_worldmodel.world.snv_pool import stack_options


def _builds(cls):
    """Whether the stable-envs class builds here; the MuJoCo 3.17 families
    build in the mujoco-317 CI job only."""
    if cls not in snv.list_envs():
        return False
    try:
        snv.make(cls, num_envs=1).close()
    except (ImportError, RuntimeError):
        return False
    return True


IDS = sorted(k for k, r in RECORDS.items() if _builds(r.cls))
DUMMY = 'swm-test/SnvDummy-v0'


class _DummyAdapter(Adapter):
    """TwoRoom with an SWM-held leaf, a renamed leaf and no dataset
    mapping."""

    def make_variation(self):
        return (
            Native()
            | Renamed({'agent.pace': 'agent.speed'})
            | SwmHeld(
                {
                    'visual.tint': Leaf(
                        space=swm_spaces.Box(
                            low=0.0,
                            high=1.0,
                            shape=(3,),
                            dtype=np.float32,
                            init_value=np.full(3, 0.5, np.float32),
                        )
                    ),
                    'visual.mode': Leaf(
                        space=swm_spaces.Discrete(4, init_value=1)
                    ),
                }
            )
        )


@pytest.fixture
def dummy():
    """A test-registered id that is not on stable-envs in SWM."""
    from dataclasses import replace

    RECORDS[DUMMY] = replace(TWO_ROOM, adapter=_DummyAdapter)
    gym.register(
        id=DUMMY,
        entry_point='stable_worldmodel.envs.snv:SnvEnv',
        kwargs={'env_name': DUMMY},
    )
    yield DUMMY
    del RECORDS[DUMMY]
    gym.registry.pop(DUMMY)


def _move(pool, steps):
    for _ in range(steps):
        pool.step(np.ones((pool.num_envs, 2), np.float32))


# C2: reset-leaf columns record the start of the episode.


@pytest.mark.parametrize('names', [['all'], ['agent'], ['agent.position']])
def test_reset_leaf_columns_keep_the_start_after_steps(names):
    pool = SnvPool('swm/TwoRoom-v1', num_envs=3, image_shape=(8, 8))
    _, infos = pool.reset(seed=4, options={'variation': names})
    start = infos['state'][:, 0].copy()
    np.testing.assert_array_equal(
        infos['variation.agent.position'][:, 0], start
    )
    _move(pool, 5)
    infos = pool._infos
    assert not np.array_equal(infos['state'][:, 0], start)
    np.testing.assert_array_equal(
        infos['variation.agent.position'][:, 0], start
    )
    if names == ['all']:
        target = infos['variation.target.position'][:, 0]
        np.testing.assert_array_equal(target, infos['goal_state'][:, 0])
    pool.close()


def test_group_names_give_one_column_per_leaf():
    pool = SnvPool('swm/TwoRoom-v1', num_envs=2)
    _, infos = pool.reset(seed=0, options={'variation': ['door']})
    door = [k for k in pool.variation_space.names() if k.startswith('door.')]
    assert door
    assert {k for k in infos if k.startswith('variation.')} == {
        f'variation.{k}' for k in door
    }
    pool.close()


# C3: the device is CPU unless the caller opts in.


@pytest.mark.parametrize('env_id', IDS)
def test_device_defaults_to_cpu(env_id):
    pool = SnvPool(env_id, num_envs=1)
    assert pool.env.device.type == 'cpu'
    pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
@pytest.mark.parametrize('env_id', IDS)
def test_cuda_opt_in(env_id):
    world = swm.World(env_id, num_envs=4, image_shape=(32, 32), device='cuda')
    assert world.envs.env.device.type == 'cuda'
    world.set_policy(RandomPolicy(seed=0))
    world.reset(seed=0, options={'variation': ['all']})
    state = world.envs.state
    for name in world.envs.variation_values():
        assert state[name].device.type == 'cuda', name
    world.envs.reset(
        seed=[None, 5, None, None],
        options={'variation': ['all']},
        mask=[0, 1, 0, 0],
    )
    for _ in range(3):
        world.infos = world.envs.step(world.policy.get_action(world.infos))[-1]
    assert world.infos['pixels'].shape == (4, 1, 32, 32, 3)
    assert isinstance(world.infos['pixels'], np.ndarray)
    world.close()


def test_pusht_partial_reset_with_another_variation():
    pool = SnvPool('swm/PushT-v1', num_envs=4, image_shape=(16, 16))
    _, infos = pool.reset(seed=0, options={'variation': ['all']})
    kept = infos['state'][[0, 2, 3], 0].copy()
    _, infos = pool.reset(seed=[None, 5, None, None], mask=[0, 1, 0, 0])
    np.testing.assert_array_equal(infos['state'][[0, 2, 3], 0], kept)
    pool.step(np.zeros((4, 2), np.float32))
    pool.close()


# C4: init_value goes through the variation map for every id.


def test_init_value_sets_a_stable_envs_default():
    color = np.array([10, 200, 30], np.uint8)
    pool = SnvPool(
        'swm/PushT-v1', num_envs=2, init_value={'background.color': color}
    )
    pool.reset(seed=0)
    np.testing.assert_array_equal(
        pool.variation_values()['background.color'], [color, color]
    )
    space = pool.variation_space['background']['color']
    np.testing.assert_array_equal(space.init_value, color)
    pool.close()


def test_init_value_of_a_reset_leaf_starts_there():
    start = np.array([40.0, 60.0], np.float32)
    speed = np.array([3.0], np.float32)
    pool = SnvPool(
        'swm/TwoRoom-v1',
        num_envs=2,
        init_value={'agent.position': start, 'agent.speed': speed},
    )
    _, infos = pool.reset(seed=1, options={'variation': []})
    np.testing.assert_allclose(infos['state'][:, 0], [start, start])
    np.testing.assert_allclose(
        pool.variation_values()['agent.speed'], [speed, speed]
    )
    _, infos = pool.reset(seed=1, options={'variation': ['agent.position']})
    assert not np.allclose(infos['state'][:, 0], start)
    pool.close()


def test_init_value_does_not_pin_a_leaf_that_a_default_reset_draws():
    """The SWM env reset its space to ``init_value`` and then drew its
    default leaves, so ``agent.position`` is drawn on a reset without the
    ``variation`` option."""
    start = np.array([50.0, 112.0], np.float32)
    pool = SnvPool(
        'swm/TwoRoom-v1', num_envs=4, init_value={'agent.position': start}
    )
    space = pool.variation_space['agent']['position']
    np.testing.assert_array_equal(space.value, start)
    _, infos = pool.reset(seed=0)
    assert not np.allclose(infos['state'][:, 0], start)
    _, infos = pool.reset(seed=0, options={'variation': []})
    np.testing.assert_allclose(infos['state'][:, 0], [start] * 4)
    pool.close()


def test_init_value_keeps_a_variation_set_in_bind(dummy):
    from dataclasses import replace

    class Bound(Adapter):
        def bind(self, pool):
            super().bind(pool)
            pool.env.set_variation({'rendering.render_target': [1]})

    RECORDS[dummy] = replace(TWO_ROOM, adapter=Bound)
    pool = SnvPool(
        dummy,
        num_envs=2,
        init_value={'agent.speed': np.array([3.0], np.float32)},
    )
    pool.reset(seed=0)
    values = pool.variation_values()
    np.testing.assert_array_equal(values['rendering.render_target'], [1, 1])
    np.testing.assert_allclose(values['agent.speed'], [[3.0], [3.0]])
    pool.close()


def test_init_value_of_an_swm_held_and_a_renamed_leaf(dummy):
    tint = np.array([0.1, 0.2, 0.3], np.float32)
    pace = np.array([4.0], np.float32)
    pool = SnvPool(
        dummy, num_envs=2, init_value={'visual.tint': tint, 'agent.pace': pace}
    )
    pool.reset(seed=0, options={'variation': []})
    values = pool.variation_values()
    np.testing.assert_allclose(values['visual.tint'], [tint, tint])
    np.testing.assert_allclose(values['agent.pace'], [pace, pace])
    np.testing.assert_allclose(values['agent.speed'], [pace, pace])
    pool.close()


@pytest.mark.parametrize(
    'init_value',
    [{'nope.leaf': 1}, {'agent.speed': np.array([999.0], np.float32)}],
)
def test_bad_init_value_raises(init_value):
    with pytest.raises(ValueError, match='init_value'):
        SnvPool('swm/TwoRoom-v1', num_envs=1, init_value=init_value)


def test_variation_space_is_an_swm_space(dummy):
    for env_id in (*IDS, dummy):
        pool = SnvPool(env_id, num_envs=1)
        assert isinstance(pool.variation_space, swm_spaces.Dict)
        pool.close()


# The SWM-held sampler.


def test_swm_held_leaves_follow_the_row_seed(dummy):
    def draw(seed):
        pool = SnvPool(dummy, num_envs=3)
        pool.reset(seed=seed, options={'variation': ['visual']})
        values = {k: v.copy() for k, v in pool.variation_values().items()}
        pool.close()
        return values

    a, b, c = draw(5), draw(5), draw(6)
    np.testing.assert_array_equal(a['visual.tint'], b['visual.tint'])
    assert not np.array_equal(a['visual.tint'], c['visual.tint'])
    assert len({tuple(v) for v in a['visual.tint']}) == 3
    assert ((a['visual.tint'] >= 0) & (a['visual.tint'] <= 1)).all()
    assert set(a['visual.mode'].tolist()) <= {0, 1, 2, 3}
    np.testing.assert_array_equal(
        a['visual.tint'][1], draw(6)['visual.tint'][0]
    )


def test_swm_held_values_per_env_and_defaults(dummy):
    pool = SnvPool(dummy, num_envs=2, image_shape=(8, 8))
    tint = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], np.float32)
    _, infos = pool.reset(
        seed=0,
        options={
            'variation': ['visual.tint'],
            'variation_values': {'visual.tint': tint},
        },
    )
    np.testing.assert_array_equal(infos['variation.visual.tint'][:, 0], tint)
    pool.reset(seed=0)
    np.testing.assert_array_equal(
        pool.variation_values()['visual.tint'], np.full((2, 3), 0.5)
    )
    with pytest.raises(ValueError, match='out of the variation space'):
        pool.reset(
            options={'variation_values': {'visual.tint': np.full(3, 2.0)}}
        )
    with pytest.raises(ValueError, match='no variation leaf'):
        pool.reset(options={'variation': ['nope']})
    pool.close()


# C5: gym.make frames at the SWM render size.


@pytest.mark.parametrize('env_id', IDS)
def test_gym_make_render_size(env_id):
    from stable_worldmodel.envs.snv import frame_shape

    env = gym.make(env_id)
    env.reset(seed=0)
    pool = env.unwrapped._pool
    assert pool.frame_shape == frame_shape(pool.frame_size)
    assert env.render().shape == (*pool.frame_shape, 3)
    env.close()


def test_frames_that_are_not_square():
    from dataclasses import replace

    RECORDS[DUMMY] = replace(TWO_ROOM, render_size=(100, 150))
    gym.register(
        id=DUMMY,
        entry_point='stable_worldmodel.envs.snv:SnvEnv',
        kwargs={'env_name': DUMMY},
    )
    try:
        env = gym.make(DUMMY)
        env.reset(seed=0)
        assert env.unwrapped._pool.frame_shape == (100, 150)
        assert env.render().shape == (100, 150, 3)
        env.close()
        pool = SnvPool(DUMMY, num_envs=2, image_shape=(30, 40))
        _, infos = pool.reset(seed=0)
        assert infos['pixels'].shape == (2, 1, 30, 40, 3)
        pool.close()
    finally:
        del RECORDS[DUMMY]
        gym.registry.pop(DUMMY)


def test_gym_make_render_size_follows_resolution():
    env = gym.make('swm/PushT-v1', resolution=96)
    env.reset(seed=0)
    assert env.render().shape == (96, 96, 3)
    env.close()


# C6: render_time.


@pytest.mark.parametrize('env_id', IDS)
def test_render_time_column(env_id):
    pool = SnvPool(env_id, num_envs=3, image_shape=(16, 16))
    _, infos = pool.reset(seed=0)
    assert infos['render_time'].shape == (3, 1)
    assert infos['render_time'].dtype == np.float64
    assert (infos['render_time'] > 0).all()
    pool.close()
    pool = SnvPool(env_id, num_envs=3)
    _, infos = pool.reset(seed=0)
    assert 'render_time' not in infos
    pool.close()


# C7: one source_info per State, frames for reset rows only.


class _Count:
    def __init__(self, fn):
        self.fn, self.calls = fn, []

    def __call__(self, *args, **kwargs):
        self.calls.append(args)
        return self.fn(*args, **kwargs)


def test_one_source_info_call_per_step():
    pool = SnvPool('swm/PushT-v1', num_envs=2, image_shape=(8, 8))
    count = _Count(pool.env.source_info)
    pool.env.source_info = count
    pool.reset(seed=0)
    assert len(count.calls) == 1
    for n in range(2, 5):
        pool.step(np.zeros((2, 2), np.float32))
        assert len(count.calls) == n
    pool.state.source_info.pos_agent
    assert len(count.calls) == 4
    pool.close()


def test_gym_make_step_calls_source_info_once():
    env = gym.make('swm/PushT-v1')
    pool = env.unwrapped._pool
    count = _Count(pool.env.source_info)
    pool.env.source_info = count
    env.reset(seed=0)
    env.step(env.action_space.sample())
    assert len(count.calls) == 2
    env.close()


def _rows_of(value) -> int:
    """Number of rows of a render input: a State, a RenderState or rows."""
    if hasattr(value, 'batch_size'):
        return int(value.batch_size[0])
    return len(value)


@pytest.mark.parametrize('env_id', IDS)
def test_partial_reset_draws_only_the_reset_rows(env_id):
    pool = SnvPool(env_id, num_envs=3, image_shape=(16, 16))
    pool.reset(seed=0, options={'variation': ['all']})
    space = pool.single_action_space
    pool.step(np.zeros((3, *space.shape), space.dtype))
    count = _Count(pool.env.render)
    pool.env.render = count
    _, infos = pool.reset(
        seed=[None, 7, None],
        options={'variation': ['all']},
        mask=np.array([0, 1, 0]),
    )
    drawn = [_rows_of(args[0]) for args in count.calls if args]
    assert drawn and set(drawn) == {1}
    pool.env.render = count.fn
    want = pool._resize(pool.env.render()[1:2]).numpy()
    np.testing.assert_array_equal(infos['pixels'][1:2, 0], want)
    pool.close()


def test_string_columns_and_transform_warning():
    pool = SnvPool(
        'swm/PushT-v1',
        num_envs=2,
        image_shape=(8, 8),
        image_transform=lambda image: np.asarray(image)[..., 0],
    )
    with pytest.warns(UserWarning, match='PIL'):
        _, infos = pool.reset(seed=0)
    assert infos['env_name'] == [['PushT'], ['PushT']]
    assert tuple(infos['pixels'].shape) == (2, 1, 8, 8)
    pool.close()


# C8: per-env reset options and dataset-driven evaluation.


def test_stack_options():
    rows = np.ones(3, bool)
    a = np.array([1.0, 2.0])
    same = stack_options([{'state': a}] * 3, rows)
    np.testing.assert_array_equal(same['state'], a)
    many = stack_options(
        [{'state': a + i, 'variation_values': {'x': i}} for i in range(3)],
        rows,
    )
    assert many['state'].shape == (3, 2)
    np.testing.assert_array_equal(many['variation_values']['x'], [0, 1, 2])
    held = stack_options(
        [{'state': a}, {'state': a + 5}, {'state': a}], np.array([1, 0, 1])
    )
    np.testing.assert_array_equal(held['state'], a)
    with pytest.raises(NotImplementedError, match='variation list'):
        stack_options([{'variation': ['a']}, {'variation': ['b']}], [1, 1])
    with pytest.raises(ValueError, match='same reset option keys'):
        stack_options([{'state': a}, {}], [1, 1])


def test_per_env_reset_options_start_each_env():
    starts = np.array([[40.0, 50.0], [60.0, 70.0]], np.float32)
    pool = SnvPool('swm/TwoRoom-v1', num_envs=2)
    _, infos = pool.reset(
        seed=0,
        options=[{'state': starts[0]}, {'state': starts[1]}],
    )
    np.testing.assert_allclose(infos['state'][:, 0], starts)
    pool.close()


class _Dataset:
    """Two episodes of three steps with TwoRoom columns."""

    column_names = ['pixels', 'pos_agent', 'action']

    def load_chunk(self, episodes, start, end):
        out = []
        for e in episodes:
            n = 3
            pos = np.stack(
                [[40.0 + 10 * e + t, 60.0] for t in range(n)]
            ).astype(np.float32)
            out.append(
                {
                    'pixels': torch.zeros(n, 3, 16, 16, dtype=torch.uint8),
                    'pos_agent': pos,
                    'action': np.zeros((n, 2), np.float32),
                }
            )
        return out


def test_dataset_evaluation_starts_from_the_dataset():
    world = swm.World(
        'swm/TwoRoom-v1', num_envs=2, image_shape=(16, 16), max_episode_steps=4
    )
    world.set_policy(TwoRoomExpert(seed=0))
    seen = {}
    reset = world.reset

    def spy(seed=None, options=None):
        reset(seed=seed, options=options)
        seen['state'] = world.infos['state'][:, 0].copy()
        seen['goal'] = world.infos['goal_state'][:, 0].copy()

    world.reset = spy
    results = world.evaluate(
        dataset=_Dataset(),
        episodes_idx=[0, 1],
        start_steps=[0, 0],
        goal_offset=2,
        eval_budget=2,
    )
    np.testing.assert_allclose(seen['state'], [[40.0, 60.0], [50.0, 60.0]])
    np.testing.assert_allclose(seen['goal'], [[42.0, 60.0], [52.0, 60.0]])
    assert results['episode_successes'].shape == (2,)
    world.close()


def test_dataset_evaluation_of_an_unmapped_id_raises(dummy):
    world = swm.World(dummy, num_envs=2, image_shape=(16, 16))
    world.set_policy(RandomPolicy(seed=0))
    with pytest.raises(NotImplementedError, match='W8') as error:
        world.evaluate(
            dataset=_Dataset(),
            episodes_idx=[0, 1],
            start_steps=[0, 0],
            goal_offset=1,
            eval_budget=1,
        )
    assert W8 in str(error.value)
    world.close()


# C12: ids, resampling.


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


def test_nearest_resize_matches_pil():
    from PIL import Image

    pool = SnvPool(
        'swm/PushT-v1',
        num_envs=2,
        image_shape=(56, 56),
        image_resample='nearest',
    )
    _, infos = pool.reset(seed=0)
    frames = pool.env.render().numpy()
    want = np.stack(
        [
            np.asarray(Image.fromarray(f).resize((56, 56), Image.NEAREST))
            for f in frames
        ]
    )
    np.testing.assert_array_equal(infos['pixels'][:, 0], want)
    pool.close()


@pytest.mark.parametrize('resample', ['lanczos', 'box', 'hamming'])
def test_resample_without_a_batched_resize_raises(resample):
    with pytest.raises(ValueError, match='no batched resize'):
        SnvPool(
            'swm/PushT-v1',
            num_envs=1,
            image_shape=(32, 32),
            image_resample=resample,
        )


def test_native_render_is_not_a_world_argument():
    import inspect

    assert 'native_render' not in inspect.signature(swm.World).parameters


def test_record_defaults():
    record = Record(
        cls='TwoRoom',
        env_name=None,
        observation_space=gym.spaces.Box(0, 1, (2,)),
        observation=('observation',),
    )
    assert record.adapter is Adapter
    assert record.render_size == 224 and record.action_dtype is None


def test_native_groups_and_update_state():
    from dataclasses import replace

    class Groups(Adapter):
        def make_variation(self):
            return Native(groups=('door', 'wall'))

    RECORDS[DUMMY] = replace(TWO_ROOM, adapter=Groups)
    gym.register(
        id=DUMMY,
        entry_point='stable_worldmodel.envs.snv:SnvEnv',
        kwargs={'env_name': DUMMY},
    )
    try:
        pool = SnvPool(DUMMY, num_envs=2, image_shape=(8, 8))
        assert {k.split('.')[0] for k in pool.variation_space.names()} == {
            'door',
            'wall',
        }
        pool.reset(seed=0)
        before = pool._infos['state'].copy()
        state = pool.env.reset(seed=9, options={'variation': []})
        cols = pool.update_state(state, rows=np.array([False, True]))
        infos = pool._infos
        np.testing.assert_array_equal(infos['state'][0], before[0])
        np.testing.assert_array_equal(infos['state'][1, 0], cols['state'][1])
        pool.close()
    finally:
        del RECORDS[DUMMY]
        gym.registry.pop(DUMMY)


# The pool writes the State of after_reset and update_state into the env.


class _MovingAdapter(Adapter):
    """Moves the agent of the reset rows to (50, 60) and does not write
    the State into the env."""

    def after_reset(self, state, options, rows):
        import stable_envs as snv

        state = state.clone()
        position = snv.get_field(state, 'agent/position').clone()
        position[torch.as_tensor(rows)] = torch.tensor([50.0, 60.0])
        snv.set_field(state, 'agent/position', position)
        return state

    def columns(self, state, out, source, rows):
        assert rows.dtype == bool and rows.shape == (self.pool.num_envs,)
        return super().columns(state, out, source, rows)


def test_pool_writes_the_after_reset_state(dummy):
    from dataclasses import replace

    RECORDS[dummy] = replace(TWO_ROOM, adapter=_MovingAdapter)
    pool = SnvPool(dummy, num_envs=2, image_shape=(224, 224))
    _, infos = pool.reset(seed=0)
    live = pool.env.get_state()
    import stable_envs as snv

    np.testing.assert_array_equal(
        snv.get_field(live, 'agent/position').numpy(), [[50, 60], [50, 60]]
    )
    np.testing.assert_array_equal(
        infos['pixels'][:, 0], pool.env.render(live).numpy()
    )
    _, _, _, _, infos = pool.step(np.zeros((2, 2), np.float32))
    np.testing.assert_array_equal(infos['state'][:, 0], [[50, 60], [50, 60]])
    pool.close()


@pytest.mark.parametrize('snap', [False, True])
def test_update_state_writes_the_env_and_snaps_on_request(snap):
    import stable_envs as snv

    pool = SnvPool('swm/TwoRoom-v1', num_envs=2, image_shape=(8, 8))
    _, infos = pool.reset(seed=0, options={'variation': ['target.position']})
    start = infos['variation.target.position'][:, 0].copy()
    state = pool.env.get_state().clone()
    target = snv.get_field(state, 'target/position').clone()
    target[1] = torch.tensor([30.0, 40.0])
    snv.set_field(state, 'target/position', target)
    pool.update_state(state, rows=np.array([False, True]), snap=snap)
    live = snv.get_field(pool.env.get_state(), 'target/position')
    np.testing.assert_array_equal(live[1].numpy(), [30, 40])
    column = pool._infos['variation.target.position'][:, 0]
    np.testing.assert_array_equal(column[0], start[0])
    np.testing.assert_array_equal(column[1], [30, 40] if snap else start[1])
    pool.close()


# Seeded resets reseed the SWM generator. The ids follow the seed as the
# old ids followed the env's np_random. Leaves that stable-envs draws take
# fresh entropy on an unseeded reset, as the old variation_space.seed(None).


def test_unseeded_resets_follow_an_earlier_seed(dummy):
    def run():
        pool = SnvPool(dummy, num_envs=2)
        names = {'variation': ['visual']}
        pool.reset(seed=3, options=names)
        out = []
        for _ in range(2):
            _, infos = pool.reset(options=names)
            values = pool.variation_values()
            out.append(
                (infos['id'][:, 0].copy(), values['visual.tint'].copy())
            )
        pool.close()
        return out

    first, second = run(), run()
    for a, b in zip(first, second, strict=True):
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)
    assert not np.array_equal(first[0][1], first[1][1])


# Reset leaves read the State, not the variation of the last episode.


class _MissingReadAdapter(Adapter):
    def make_variation(self):
        from stable_worldmodel.envs.snv import VariationMap

        return Native() | VariationMap(
            {
                'agent.ghost': Leaf(
                    space=swm_spaces.Box(
                        low=0.0, high=1.0, shape=(2,), dtype=np.float32
                    ),
                    read='agent.ghost_position',
                )
            }
        )


def test_reset_leaf_read_of_a_missing_name_raises(dummy):
    from dataclasses import replace

    RECORDS[dummy] = replace(TWO_ROOM, adapter=_MissingReadAdapter)
    pool = SnvPool(dummy, num_envs=1)
    with pytest.raises(KeyError, match='ghost_position'):
        pool.reset(seed=0)
    pool.close()


# Names, values and spaces that reach stable-envs.


def _spy_reset(pool):
    calls = []
    reset = pool.env.reset

    def spy(*args, **kwargs):
        calls.append(kwargs.get('options'))
        return reset(*args, **kwargs)

    pool.env.reset = spy
    return calls


def test_group_and_all_names_reach_stable_envs():
    pool = SnvPool('swm/TwoRoom-v1', num_envs=2)
    calls = _spy_reset(pool)
    pool.reset(seed=0, options={'variation': ['door']})
    pool.reset(seed=0, options={'variation': ['all']})
    pool.reset(seed=0, options={'variation': ['door.size', 'target']})
    assert calls[0]['variation'] == ['door']
    assert calls[1]['variation'] == ['all']
    assert calls[2]['variation'] == ['door.size', 'target']
    pool.close()


def test_names_of_a_map_without_every_leaf(dummy):
    """``'all'`` keeps the leaves that the map leaves out at their
    installed values; a group that the map covers keeps its name."""
    from dataclasses import replace

    class Partial(Adapter):
        def make_variation(self):
            return Native(exclude=('agent.color',)) | SwmHeld(
                {
                    'visual.mode': Leaf(
                        space=swm_spaces.Discrete(4, init_value=0)
                    )
                }
            )

    RECORDS[dummy] = replace(TWO_ROOM, adapter=Partial)
    pool = SnvPool(dummy, num_envs=2)
    calls = _spy_reset(pool)
    _, infos = pool.reset(seed=0, options={'variation': ['all']})
    assert calls[0]['variation'] == ['all']
    kept = calls[0]['variation_values']['agent.color']
    np.testing.assert_array_equal(kept, pool.installed_leaf('agent.color'))
    pool.reset(seed=0, options={'variation': ['agent.speed', 'door']})
    assert calls[1]['variation'] == ['agent.speed', 'door']
    names = pool.adapter.variation._group_names(['agent.speed'])
    assert names == ['agent.speed']
    pool.close()


def test_variation_values_keep_their_precision():
    pool = SnvPool('swm/TwoRoom-v1', num_envs=1)
    calls = _spy_reset(pool)
    value = np.array([2.0000001], np.float64)
    pool.reset(
        seed=0,
        options={'variation': [], 'variation_values': {'agent.speed': value}},
    )
    sent = calls[0]['variation_values']['agent.speed']
    assert np.asarray(sent).dtype == np.float64
    np.testing.assert_array_equal(sent, value)
    pool.close()


def test_native_space_and_dtype_overrides(dummy):
    from dataclasses import replace

    radius = swm_spaces.Box(
        low=7.0, high=14.0, shape=(), dtype=np.float32, init_value=7.0
    )

    class Spaces(Adapter):
        def make_variation(self):
            return Native(spaces={'agent.radius': radius}, dtype=np.float64)

    RECORDS[dummy] = replace(TWO_ROOM, adapter=Spaces)
    pool = SnvPool(dummy, num_envs=2)
    assert pool.variation_space['agent']['radius'].shape == ()
    assert pool.variation_space['agent']['speed'].dtype == np.float64
    assert pool.variation_space['agent']['position'].dtype == np.float64
    _, infos = pool.reset(
        seed=0,
        options={
            'variation': ['agent.radius'],
            'variation_values': {'agent.radius': np.array([8.0, 9.0])},
        },
    )
    np.testing.assert_allclose(infos['variation.agent.radius'][:, 0], [8, 9])
    assert pool.variation_values()['agent.speed'].dtype == np.float64
    pool.close()


def test_leaf_read_of_a_stable_envs_leaf(dummy):
    from dataclasses import replace

    from stable_worldmodel.envs.snv import VariationMap

    class Read(Adapter):
        def make_variation(self):
            return Native() | VariationMap(
                {
                    'speed.copy': Leaf(
                        space=swm_spaces.Box(
                            low=0.0, high=10.0, shape=(1,), dtype=np.float32
                        ),
                        read='variation:agent.speed',
                    )
                }
            )

    RECORDS[dummy] = replace(TWO_ROOM, adapter=Read)
    pool = SnvPool(dummy, num_envs=2)
    pool.reset(seed=0, options={'variation': ['agent.speed']})
    values = pool.variation_values()
    np.testing.assert_array_equal(values['speed.copy'], values['agent.speed'])
    pool.close()


# Hooks: previous State, reset rows only, gym_info source, exposed methods.


class _HookAdapter(Adapter):
    seen: list = []
    exposed = ('double',)

    def reset_options(self, options, rows, state):
        _HookAdapter.seen.append(
            None if state is None else state.agent.position.clone()
        )
        return options

    def columns(self, state, out, source, rows):
        cols = super().columns(state, out, source, rows)
        if out is None:
            cols['extra'] = state.agent.position[torch.as_tensor(rows)] * 0 + (
                len(_HookAdapter.seen)
            )
        else:
            cols['extra'] = state.agent.position * 0
        return cols

    def gym_info(self, info, phase, source):
        info['phase'] = phase
        return info

    def double(self, x):
        return 2 * x


def test_adapter_hooks(dummy):
    from dataclasses import replace

    RECORDS[dummy] = replace(TWO_ROOM, adapter=_HookAdapter)
    _HookAdapter.seen = []
    pool = SnvPool(dummy, num_envs=3)
    _, infos = pool.reset(seed=0)
    assert _HookAdapter.seen[0] is None
    np.testing.assert_array_equal(infos['extra'][:, 0], np.ones((3, 2)))
    pool.step(np.zeros((3, 2), np.float32))
    before = pool.state.agent.position.clone()
    _, infos = pool.reset(seed=[None, 4, None], mask=[0, 1, 0])
    torch.testing.assert_close(_HookAdapter.seen[1], before)
    np.testing.assert_array_equal(infos['extra'][:, 0, 0], [0, 2, 0])
    np.testing.assert_array_equal(pool.state.extra[:, 0].numpy(), [0, 2, 0])
    infos['extra'] = None
    assert pool._infos['extra'] is not None
    pool.close()
    env = gym.make(dummy)
    _, info = env.reset(seed=0)
    assert info['phase'] == 'reset'
    assert env.unwrapped.double(3) == 6
    pool = env.unwrapped._pool
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        assert pool.envs[0].unwrapped.double(2) == 4
    env.close()


def test_goal_frames_at_the_drawn_size():
    pool = SnvPool('swm/PushT-v1', num_envs=3, image_shape=(16, 16))
    count = _Count(pool.env.goal_render_state)
    pool.env.goal_render_state = count
    _, infos = pool.reset(seed=0)
    goal = pool.frames([0, 1, 2], goal=True)
    assert tuple(goal.shape) == (3, 224, 224, 3)
    assert len(count.calls) == 1
    want = pool._resize(goal).numpy()
    np.testing.assert_array_equal(infos['goal'][:, 0], want)
    pool.close()


def test_stack_options_keeps_dicts_per_env():
    rows = np.ones(2, bool)
    out = stack_options([{'task': {'a': 1}}, {'task': {'a': 2}}], rows)
    assert out['task'] == [{'a': 1}, {'a': 2}]
    out = stack_options([{'task': {'a': 1}}, {'task': {'a': 1}}], rows)
    assert out['task'] == {'a': 1}


def test_update_state_without_a_write_and_copies():
    pool = SnvPool('swm/TwoRoom-v1', num_envs=2)
    pool.reset(seed=0)
    count = _Count(pool.env.set_state)
    pool.env.set_state = count
    state = pool.env.get_state()
    cols = pool.update_state(state, write=False)
    assert not count.calls
    cols['state'][:] = -1
    assert (pool._infos['state'] != -1).all()
    pool.close()


def test_unused_callables_warn_once():
    world = swm.World('swm/TwoRoom-v1', num_envs=2, image_shape=(16, 16))
    world.set_policy(TwoRoomExpert(seed=0))
    callables = [
        {'method': '_set_state', 'args': {}},
        {'method': 'set_other', 'args': {}},
    ]
    kwargs = dict(
        dataset=_Dataset(),
        episodes_idx=[0, 1],
        start_steps=[0, 0],
        goal_offset=1,
        eval_budget=1,
        callables=callables,
    )
    with pytest.warns(UserWarning, match='set_other'):
        world.evaluate(**kwargs)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        world.evaluate(**kwargs)
    assert not [w for w in seen if 'callables' in str(w.message)]
    world.close()


def test_deprecated_env_takes_the_old_positional_arguments():
    from stable_worldmodel.envs.snv import SnvEnv, deprecated_env

    Old = deprecated_env(
        'swm/PushT-v1', 'OldPushT', ('block_cog', 'damping', 'render_action')
    )
    with pytest.warns(DeprecationWarning, match='OldPushT'):
        env = Old(None, 0)
    assert isinstance(env, SnvEnv)
    env.close()
    with pytest.raises(TypeError, match='positional'):
        Old(None, 0, False, 1)
    with pytest.raises(TypeError, match='two values'):
        Old(None, block_cog=None)


@pytest.mark.parametrize('env_id', IDS)
def test_state_reads_the_columns_after_the_first_reset(env_id):
    pool = SnvPool(env_id, num_envs=2)
    pool.reset(seed=0)
    assert pool._last_columns
    assert pool.state._columns is pool._last_columns
    pool.close()
