import numpy as np
import pytest

from stable_worldmodel.envs.pusht.env import PushT


@pytest.mark.parametrize('scale', [20, 60])
def test_pusht_default_tee_respects_block_scale_variation(scale):
    env = PushT()
    try:
        env.reset(
            seed=0,
            options={'variation_values': {'block.scale': scale}},
        )
        x_coordinates = [
            vertex.x
            for shape in env.block.shapes
            for vertex in shape.get_vertices()
        ]

        assert max(x_coordinates) - min(x_coordinates) == pytest.approx(
            4 * scale
        )
    finally:
        env.close()


@pytest.mark.parametrize(
    'shape,angle,expected_success,expected_distance',
    [
        ('L', np.pi, False, np.pi),
        ('T', np.pi, False, np.pi),
        ('Z', np.pi, True, np.pi),
        ('square', np.pi / 2, True, np.pi / 2),
        ('I', np.pi, True, np.pi),
        ('small_tee', np.pi, False, np.pi),
        ('+', np.pi / 2, True, np.pi / 2),
    ],
)
def test_pusht_eval_state_respects_block_shape_rotation_symmetry(
    shape,
    angle,
    expected_success,
    expected_distance,
):
    env = PushT()
    env.variation_space.set_value({'block.shape': env.shapes.index(shape)})

    goal_state = np.array([100.0, 100.0, 256.0, 256.0, 0.0, 0.0, 0.0])
    cur_state = goal_state.copy()
    cur_state[4] = angle

    success, distance = env.eval_state(goal_state, cur_state)

    assert bool(success) is expected_success
    assert distance == pytest.approx(expected_distance)


def test_pusht_set_state_gives_back_the_exact_state():
    # several of these seeds sample a start where the agent overlaps the block
    state = np.array([100.0, 100.0, 300.0, 300.0, 0.7, 150.0, -80.0])
    env = PushT()
    try:
        for seed in range(40):
            env.reset(seed=seed)
            env._set_state(state)
            np.testing.assert_allclose(env._get_obs(), state, atol=1e-9)
    finally:
        env.close()


@pytest.mark.parametrize('agent_x', [200.0, 227.7])
def test_pusht_rollout_after_set_state_ignores_what_came_before(agent_x):
    # 200: agent 25 px left of the block; 227.7: agent about 2 px into it
    state = np.array([agent_x, 315.0, 300.0, 300.0, 0.3, 0.0, 0.0])
    env = PushT()
    try:
        end_states = []
        for seed in range(40):
            env.reset(seed=seed)
            rng = np.random.default_rng(seed)
            for _ in range(seed % 4 * 5):  # 0 to 15 steps of pushing first
                to_block = env.block.position - env.agent.position
                action = np.asarray(to_block) / 100 + rng.normal(0, 0.2, 2)
                env.step(np.clip(action, -1, 1))
            env._set_state(state)
            for _ in range(10):
                obs, *_ = env.step(np.array([0.5, 0.0]))
            end_states.append(obs['state'])

        end_states = np.array(end_states)
        assert np.linalg.norm(end_states[0, 2:4] - state[2:4]) > 50
        np.testing.assert_allclose(
            end_states, np.tile(end_states[0], (40, 1)), atol=1e-9
        )
    finally:
        env.close()
