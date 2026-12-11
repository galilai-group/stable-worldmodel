from stable_worldmodel.envs import lazy_exports

__getattr__ = lazy_exports(
    __name__,
    {
        'PushT': 'env',
        'PushTDiscrete': 'env_discrete',
        'WeakPolicy': 'expert_policy',
    },
)

__all__ = ['PushT', 'PushTDiscrete', 'WeakPolicy']
