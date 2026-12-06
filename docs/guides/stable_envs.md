---
title: Environments on stable-envs
summary: How an swm/* id runs on one batched stable-envs environment, how a family adds a Record and an Adapter, and how a policy reads policy.state.
---

Some `swm/*` ids run on one batched [stable-envs](https://github.com/galilai-group/stable-envs) environment. For these ids, `World` steps all envs in one call, and `gym.make` returns `SnvEnv`, which is a pool of one env. The ids are the keys of `stable_worldmodel.envs.snv.RECORDS`.

## Parts

| Part | File | Job |
|---|---|---|
| `Record` | `stable_worldmodel/envs/snv/core.py` | What is fixed for one id: the stable-envs class, the observation, the info columns and the state names. |
| `Adapter` | `stable_worldmodel/envs/snv/core.py` | What changes with the constructor arguments and the reset options. |
| `VariationMap` | `stable_worldmodel/envs/snv/core.py` | The SWM variation leaves of the id and how they reach stable-envs. |
| `SnvPool` | `stable_worldmodel/world/snv_pool.py` | The parts that every id shares: seeds, masks, frames, resizing, info buffers and the state router. |

## Add a family

1. Make a module `stable_worldmodel/envs/snv/<family>.py`.
2. Write an `Adapter` subclass. Override only the hooks that the id needs:
    - `configure(kwargs)`: map the SWM constructor arguments to a `Config` (stable-envs class, its arguments, `init_value`).
    - `make_variation()`: return the variation map. The default is `Native()`, the stable-envs leaves with their names. Combine maps with `|`: `Native()`, `Renamed({swm_name: snv_name})` and `SwmHeld({name: Leaf(...)})` for leaves that stable-envs does not have.
    - `reset_options(options, rows, state)` and `after_reset(state, options, rows)`: change the reset options or the reset rows.
    - `columns(state, out, source, rows)`: the info columns. Values are `(num_envs, ...)`.
    - `dataset_options(init_row, goal_row, callables)`: the reset options that start an env at a dataset row. Without it, `evaluate(dataset=...)` raises `NotImplementedError` with the text `NO_DATASET_MAPPING`.
    - `legacy`: old `envs[i].unwrapped` names. Use `refused(name, use)` for an old method that the id does not support.
3. Write one `Record` per id and give its adapter class:

    ```python
    RECORD = Record(
        cls='TwoRoom',
        env_name='TwoRoom',
        observation_space=gym.spaces.Box(0, 224, (10,), np.float32),
        observation=('observation',),
        info=('proprio', 'state'),
        names={'state': 'agent.position'},
        adapter=TwoRoomAdapter,
    )
    RECORDS = {'swm/TwoRoom-v1': RECORD}
    ```

4. Add the module's `RECORDS` to `RECORDS` in `stable_worldmodel/envs/snv/__init__.py`.
5. Register the id in `stable_worldmodel/envs/__init__.py` with the entry point `stable_worldmodel.envs.snv:SnvEnv` and `kwargs={'env_name': '<id>'}`.
6. Keep the old module paths for one release. Make old classes with `deprecated_env(swm_id, name, params)`, warn in old modules with `deprecated_module(__name__, use)`, and give lazy package attributes with `__getattr__ = lazy_exports(__name__, {name: submodule})`.

The core tests in `tests/test_snv_core.py` and `tests/envs/test_snv_world.py` run for every id in `RECORDS` whose stable-envs class builds. A family test file compares the new id with the old env from the same states. `tests/envs/_snv.py` has the shared test helpers.

## Read the state: `policy.state`

A policy reads the state of every env with `policy.state`. It is a read-only `StateRouter`:

- `policy.state.agent.position` is a `(num_envs, ...)` tensor on the env device.
- `policy.state[i]` is env `i`, with NumPy values. A 2-vector also has `.x` and `.y`.
- `policy.state['a.b']` reads the dotted name `a.b`.

The router reads a name, in this order, from:

1. The `names` of the record.
2. The fields of the stable-envs State.
3. The variation leaves of the episode.
4. The last value of the info columns.
5. `source_info.<key>`, from the stable-envs `source_info` of the State.

`state['variation:<path>']` reads the installed stable-envs variation leaf `<path>`.

The old path `world.envs.envs[i].unwrapped.<name>` reads `policy.state[i].<name>` for one release and gives a `DeprecationWarning`.
