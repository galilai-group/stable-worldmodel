"""Old SWM PushT, the reference of ``swm/PushT-v1``.

The old PushT-Discrete env still subclasses it, so its code stays in
``stable_worldmodel.envs.pusht._pymunk`` while that env is in the tree.
"""

from stable_worldmodel.envs.pusht._pymunk import PushT

__all__ = ['PushT']
