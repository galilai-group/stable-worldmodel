from stable_worldmodel.envs import lazy_exports

__getattr__ = lazy_exports(
    __name__,
    {
        'CubeEnv': 'cube_env',
        'SceneEnv': 'scene_env',
        'MazeEnv': 'maze_env',
        'ExpertPolicy': 'expert_policy',
    },
)

__all__ = ['CubeEnv', 'MazeEnv', 'SceneEnv', 'ExpertPolicy']
