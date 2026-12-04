"""iec: integrated effective connectivity (iEC) from regional time series."""
from importlib.metadata import PackageNotFoundError as _NotInstalled, version as _version

from . import datasets, nulls, prepare, weights
from .prepare import parcel_series
from .fask import fask, fask_frequencies, subsamples
from .var import PAPER_ALPHA, fit_var
from .estimate import RECIPES, group_components, iec_group, iec_person, recipe, residual_shape, zscore
from .hierarchy import band_report, compare_levels, hierarchy_levels
from .weights import check_input, weight_sensitivity

try:
    __version__ = _version('integrated-ec')
except _NotInstalled:
    __version__ = '0+unknown'
