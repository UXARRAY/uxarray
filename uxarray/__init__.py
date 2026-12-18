from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version

from . import errors, tutorial
from .constants import INT_DTYPE, INT_FILL_VALUE
from .core.api import (
    concat,
    list_grid_names,
    open_dataset,
    open_grid,
    open_mfdataset,
    open_multigrid,
)
from .core.dataarray import UxDataArray
from .core.dataset import UxDataset
from .core.parallel import map_blocks
from .grid import Grid

try:
    __version__ = _version("uxarray")
except PackageNotFoundError:
    # Placeholder version incase an error occurs, such as the library isn't installed
    __version__ = "999"


__all__ = (
    "INT_DTYPE",
    "INT_FILL_VALUE",
    "Grid",
    "UxDataArray",
    "UxDataset",
    "concat",
    "errors",
    "list_grid_names",
    "map_blocks",
    "open_dataset",
    "open_grid",
    "open_mfdataset",
    "open_multigrid",
    "tutorial",
)
