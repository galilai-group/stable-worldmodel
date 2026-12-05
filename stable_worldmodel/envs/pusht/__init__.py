from .env import PushT


def __getattr__(name):
    if name == 'WeakPolicy':
        from .expert_policy import WeakPolicy

        return WeakPolicy
    if name == 'PushTDiscrete':
        from .env_discrete import PushTDiscrete

        return PushTDiscrete
    raise AttributeError(name)


__all__ = ['PushT', 'PushTDiscrete', 'WeakPolicy']
