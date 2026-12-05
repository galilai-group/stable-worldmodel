"""DM Control ids. They run on stable-envs (see
:mod:`stable_worldmodel.envs.snv.dmc`); the names here are deprecated."""


def __getattr__(name):
    if name == 'ExpertPolicy':
        from .expert_policy import ExpertPolicy

        return ExpertPolicy
    raise AttributeError(name)


__all__ = ['ExpertPolicy']
