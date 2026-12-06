"""DM Control ids. They run on stable-envs (see
:mod:`stable_worldmodel.envs.snv.dmc`); the names here are deprecated."""

from stable_worldmodel.envs import lazy_exports

__getattr__ = lazy_exports(__name__, {'ExpertPolicy': 'expert_policy'})

__all__ = ['ExpertPolicy']
