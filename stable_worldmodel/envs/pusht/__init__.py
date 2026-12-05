from .env import PushT
from .env_discrete import PushTDiscrete


def __getattr__(name):
    if name == 'WeakPolicy':
        from .expert_policy import WeakPolicy

        return WeakPolicy
    raise AttributeError(name)


__all__ = ['PushT', 'PushTDiscrete', 'WeakPolicy']
