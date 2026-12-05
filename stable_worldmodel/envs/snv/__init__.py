"""``swm/*`` ids that run on one batched stable-envs environment.

``World`` steps every env of these ids with one ``stable_envs`` environment
(see :class:`stable_worldmodel.world.snv_pool.SnvPool`), and ``gym.make``
returns :class:`SnvEnv`, a single env over the same pool. Each id has a
:class:`Record` and an :class:`Adapter` (see
:mod:`stable_worldmodel.envs.snv.core`); each family module adds its
records to :data:`RECORDS`.
"""

from stable_worldmodel.envs.snv import fetch, nav, pusht, rocket
from stable_worldmodel.envs.snv.core import (
    W8,
    Adapter,
    Config,
    Leaf,
    Native,
    Record,
    Renamed,
    SwmHeld,
    VariationMap,
    first_column,
    flat_cat,
    frame_shape,
    per_row,
    seeded_bits,
    seeded_uniforms,
    swm_box,
)
from stable_worldmodel.envs.snv.env import (
    SnvEnv,
    deprecated_env,
    deprecated_module,
)

RECORDS: dict[str, Record] = {
    **pusht.RECORDS,
    **nav.RECORDS,
    **fetch.RECORDS,
    **rocket.RECORDS,
}
"""``swm/*`` id -> record, for the ids that run on stable-envs."""

__all__ = [
    'RECORDS',
    'W8',
    'Adapter',
    'Config',
    'Leaf',
    'Native',
    'Record',
    'Renamed',
    'SnvEnv',
    'SwmHeld',
    'VariationMap',
    'deprecated_env',
    'deprecated_module',
    'first_column',
    'flat_cat',
    'frame_shape',
    'per_row',
    'seeded_bits',
    'seeded_uniforms',
    'swm_box',
]
