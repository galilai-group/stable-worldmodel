_DEPRECATED = {
    'ExpertPolicy': 'expert_policy',
    'RocketLandingEnv': 'pyflyt_rocketlanding',
}


def __getattr__(name):
    if name in _DEPRECATED:
        import importlib

        module = importlib.import_module(f'{__name__}.{_DEPRECATED[name]}')
        return getattr(module, name)
    raise AttributeError(name)


__all__ = ['ExpertPolicy', 'RocketLandingEnv']
