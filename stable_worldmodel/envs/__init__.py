import importlib
from collections.abc import Mapping

from gymnasium.envs import registration


WORLDS = set()
DISCRETE_WORLDS = set()


def lazy_exports(package: str, names: Mapping[str, str]):
    """Module ``__getattr__`` that imports each name from its submodule on
    first access.

    Use it as ``__getattr__ = lazy_exports(__name__, {'PushT': 'env'})``
    in a package ``__init__``, so that importing the package does not
    import its submodules.

    Args:
        package: ``__name__`` of the package.
        names: ``{name: submodule}``, with the submodule relative to the
            package.
    """
    names = dict(names)

    def __getattr__(name):
        if name not in names:
            raise AttributeError(
                f'module {package!r} has no attribute {name!r}'
            )
        module = importlib.import_module(f'{package}.{names[name]}')
        return getattr(module, name)

    return __getattr__


def register(id, entry_point, discrete=False, **kwargs):
    registration.register(id=id, entry_point=entry_point, **kwargs)
    WORLDS.add(id)
    if discrete:
        DISCRETE_WORLDS.add(id)


##############
# CONTINUOUS #
##############

# register(
#     id="swm/ImagePositioning-v1",
#     entry_point="stable_worldmodel.envs.image_positioning:ImagePositioning",
# )

register(
    id='swm/PushT-v1',
    entry_point='stable_worldmodel.envs.snv:SnvEnv',
    kwargs={'env_name': 'swm/PushT-v1'},
)

register(
    id='swm/SimplePointMaze-v0',
    entry_point='stable_worldmodel.envs.simple_point_maze:SimplePointMazeEnv',
)

register(
    id='swm/TwoRoom-v1',
    entry_point='stable_worldmodel.envs.snv:SnvEnv',
    kwargs={'env_name': 'swm/TwoRoom-v1'},
)

register(
    id='swm/OGBCube-v0',
    entry_point='stable_worldmodel.envs.ogbench.cube_env:CubeEnv',
)

register(
    id='swm/OGBScene-v0',
    entry_point='stable_worldmodel.envs.ogbench.scene_env:SceneEnv',
)

register(
    id='swm/OGBMaze-v0',
    entry_point='stable_worldmodel.envs.ogbench.maze_env:MazeEnv',
)

register(
    id='swm/PFRocketLanding-v0',
    entry_point='stable_worldmodel.envs.rocket_landing.pyflyt_rocketlanding:RocketLandingEnv',
)

register(
    id='swm/HumanoidDMControl-v0',
    entry_point='stable_worldmodel.envs.snv:SnvEnv',
    kwargs={'env_name': 'swm/HumanoidDMControl-v0'},
)

register(
    id='swm/CheetahDMControl-v0',
    entry_point='stable_worldmodel.envs.snv:SnvEnv',
    kwargs={'env_name': 'swm/CheetahDMControl-v0'},
)

register(
    id='swm/HopperDMControl-v0',
    entry_point='stable_worldmodel.envs.snv:SnvEnv',
    kwargs={'env_name': 'swm/HopperDMControl-v0'},
)

register(
    id='swm/ReacherDMControl-v0',
    entry_point='stable_worldmodel.envs.snv:SnvEnv',
    kwargs={'env_name': 'swm/ReacherDMControl-v0'},
)

register(
    id='swm/WalkerDMControl-v0',
    entry_point='stable_worldmodel.envs.snv:SnvEnv',
    kwargs={'env_name': 'swm/WalkerDMControl-v0'},
)

register(
    id='swm/AcrobotDMControl-v0',
    entry_point='stable_worldmodel.envs.snv:SnvEnv',
    kwargs={'env_name': 'swm/AcrobotDMControl-v0'},
)

register(
    id='swm/PendulumDMControl-v0',
    entry_point='stable_worldmodel.envs.snv:SnvEnv',
    kwargs={'env_name': 'swm/PendulumDMControl-v0'},
)

register(
    id='swm/CartpoleDMControl-v0',
    entry_point='stable_worldmodel.envs.snv:SnvEnv',
    kwargs={'env_name': 'swm/CartpoleDMControl-v0'},
)

register(
    id='swm/BallInCupDMControl-v0',
    entry_point='stable_worldmodel.envs.snv:SnvEnv',
    kwargs={'env_name': 'swm/BallInCupDMControl-v0'},
)

register(
    id='swm/FingerDMControl-v0',
    entry_point='stable_worldmodel.envs.snv:SnvEnv',
    kwargs={'env_name': 'swm/FingerDMControl-v0'},
)

register(
    id='swm/ManipulatorDMControl-v0',
    entry_point='stable_worldmodel.envs.snv:SnvEnv',
    kwargs={'env_name': 'swm/ManipulatorDMControl-v0'},
)

register(
    id='swm/QuadrupedDMControl-v0',
    entry_point='stable_worldmodel.envs.snv:SnvEnv',
    kwargs={'env_name': 'swm/QuadrupedDMControl-v0'},
)

register(
    id='swm/Piecewise-v0',
    entry_point='stable_worldmodel.envs.piecewise.piecewise_env:PiecewiseEnv',
)

_GYM_CONTROL = 'stable_worldmodel.envs.gymnasium_control'
register(
    id='swm/CartPoleControl-v1',
    entry_point=f'{_GYM_CONTROL}.cartpole:CartPoleWrapper',
    discrete=True,
)
register(
    id='swm/MountainCarControl-v0',
    entry_point=f'{_GYM_CONTROL}.mountain_car:MountainCarWrapper',
    discrete=True,
)
register(
    id='swm/MountainCarContinuousControl-v0',
    entry_point=f'{_GYM_CONTROL}.mountain_car:MountainCarContinuousWrapper',
)
register(
    id='swm/AcrobotControl-v1',
    entry_point=f'{_GYM_CONTROL}.acrobot:AcrobotWrapper',
    discrete=True,
)
register(
    id='swm/PendulumControl-v1',
    entry_point=f'{_GYM_CONTROL}.pendulum:PendulumWrapper',
)

_FETCH_ENTRY = 'stable_worldmodel.envs.gymnasium_robotics.fetch:FetchWrapper'

# Sparse reward + flattened Box obs (default; good for behavior cloning / simple SAC)
for _swm_id, _gym_id in [
    ('swm/FetchReach-v3', 'FetchReach-v4'),
    ('swm/FetchPush-v3', 'FetchPush-v4'),
    ('swm/FetchSlide-v3', 'FetchSlide-v4'),
    ('swm/FetchPickAndPlace-v3', 'FetchPickAndPlace-v4'),
]:
    register(id=_swm_id, entry_point=_FETCH_ENTRY, kwargs={'env_id': _gym_id})

# Dense reward + flattened Box obs (standard SAC with shaped reward)
for _swm_id, _gym_id in [
    ('swm/FetchReachDense-v3', 'FetchReachDense-v4'),
    ('swm/FetchPushDense-v3', 'FetchPushDense-v4'),
    ('swm/FetchSlideDense-v3', 'FetchSlideDense-v4'),
    ('swm/FetchPickAndPlaceDense-v3', 'FetchPickAndPlaceDense-v4'),
]:
    register(id=_swm_id, entry_point=_FETCH_ENTRY, kwargs={'env_id': _gym_id})

# Sparse reward + Dict obs (observation/achieved_goal/desired_goal preserved)
# Required by goal-conditioned algorithms such as SB3's HerReplayBuffer.
for _swm_id, _gym_id in [
    ('swm/FetchReachDict-v3', 'FetchReach-v4'),
    ('swm/FetchPushDict-v3', 'FetchPush-v4'),
    ('swm/FetchSlideDict-v3', 'FetchSlide-v4'),
    ('swm/FetchPickAndPlaceDict-v3', 'FetchPickAndPlace-v4'),
]:
    register(
        id=_swm_id,
        entry_point=_FETCH_ENTRY,
        kwargs={'env_id': _gym_id, 'flatten': False},
    )

############
# DISCRETE #
############


register(
    id='swm/PushT-Discrete-v1',
    entry_point='stable_worldmodel.envs.pusht:PushTDiscrete',
    discrete=True,
)

for _swm_id, _entry in [
    (
        'swm/CraftaxPixels-v1',
        'stable_worldmodel.envs.craftax.craftax:CraftaxPixelsWrapper',
    ),
    (
        'swm/CraftaxSymbolic-v1',
        'stable_worldmodel.envs.craftax.craftax:CraftaxSymbolicWrapper',
    ),
    (
        'swm/CraftaxClassicPixels-v1',
        'stable_worldmodel.envs.craftax.craftax:CraftaxClassicPixelsWrapper',
    ),
    (
        'swm/CraftaxClassicSymbolic-v1',
        'stable_worldmodel.envs.craftax.craftax:CraftaxClassicSymbolicWrapper',
    ),
]:
    register(id=_swm_id, entry_point=_entry, discrete=True)

try:
    from stable_worldmodel.envs import ale  # noqa: F401
except ImportError:
    pass
