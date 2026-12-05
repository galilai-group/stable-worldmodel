from .env import TwoRoomEnv


def __getattr__(name):
    if name == 'ExpertPolicy':
        from .expert_policy import ExpertPolicy

        return ExpertPolicy
    raise AttributeError(name)


__all__ = ['ExpertPolicy', 'TwoRoomEnv']
