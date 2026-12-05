_LAZY = {
    'PushT': 'env',
    'PushTDiscrete': 'env_discrete',
    'WeakPolicy': 'expert_policy',
}


def __getattr__(name):
    if name in _LAZY:
        import importlib

        module = importlib.import_module(f'{__name__}.{_LAZY[name]}')
        return getattr(module, name)
    raise AttributeError(name)


__all__ = ['PushT', 'PushTDiscrete', 'WeakPolicy']
