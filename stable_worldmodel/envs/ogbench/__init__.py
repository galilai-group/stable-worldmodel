_MODULES = {
    'CubeEnv': 'cube_env',
    'SceneEnv': 'scene_env',
    'MazeEnv': 'maze_env',
    'ExpertPolicy': 'expert_policy',
}


def __getattr__(name):
    if name in _MODULES:
        import importlib

        module = importlib.import_module(f'.{_MODULES[name]}', __name__)
        return getattr(module, name)
    raise AttributeError(name)


__all__ = ['CubeEnv', 'MazeEnv', 'SceneEnv', 'ExpertPolicy']
