from stable_worldmodel.envs import lazy_exports

__getattr__ = lazy_exports(
    __name__, {'DEFAULT_VARIATIONS': 'fetch', 'FetchWrapper': 'fetch'}
)

__all__ = ['DEFAULT_VARIATIONS', 'FetchWrapper']
