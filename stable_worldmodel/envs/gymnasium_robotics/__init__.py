def __getattr__(name):
    if name in ('DEFAULT_VARIATIONS', 'FetchWrapper'):
        from . import fetch

        return getattr(fetch, name)
    raise AttributeError(name)


__all__ = ['DEFAULT_VARIATIONS', 'FetchWrapper']
