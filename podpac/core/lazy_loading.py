import importlib
import sys
import types


class _LazyModule(types.ModuleType):
    """Placeholder for a module which imports the module on first attribute access.

    Not registered in ``sys.modules``, since a lazy ``sys.modules`` entry runs submodules twice (cpython#83783).
    """

    def __getattr__(self, attr):
        return getattr(importlib.import_module(self.__name__), attr)


def lazy_module(name):
    """Return a module that is imported on first attribute access.

    Parameters
    ----------
    name : str
        Fully qualified module name, e.g. ``"rasterio"`` or ``"osgeo.gdal"``.

    Returns
    -------
    module : types.ModuleType
        The module if it is already imported, otherwise a placeholder that imports it on first attribute access.
        A missing package raises ``ModuleNotFoundError`` on that first access, not here.
    """
    return sys.modules.get(name) or _LazyModule(name)
