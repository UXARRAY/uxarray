import numpy as np
import xarray as xr
from xarray.core.utils import is_duck_dask_array


def _weighted_grid_sum(data, weights, dim):
    """Sum of ``data * weights`` over ``dim``, skipping products that are NaN.

    Gives the result of ``(data * weights).sum(dim)``, whose default skipna
    drops a product that is NaN: one with a NaN factor, or ``0 * inf``. It
    contracts with ``einsum`` instead, so it holds no product of ``data`` and
    ``weights`` unless a block holds a NaN product.
    """
    # "inner" as in xr.dot and in data * weights under the default
    # arithmetic_join
    return xr.apply_ufunc(
        _skipna_dot,
        data,
        weights,
        input_core_dims=[[dim], [dim]],
        join="inner",
        dask="allowed",
    )


def _skipna_dot(values, weights):
    """Skipna sum of ``values * weights`` along the last axis of ``values``,
    which ``weights`` (1D) runs along."""
    if is_duck_dask_array(values) or is_duck_dask_array(weights):
        return _skipna_dot_dask(values, weights)
    return _skipna_dot_numpy(values, weights)


def _skipna_dot_numpy(values, weights):
    total = np.einsum("...i,i->...", values, weights)
    # NaN propagates through the einsum, so a NaN-free result means no product
    # was NaN and skipping would have dropped nothing. Only otherwise is the
    # product held, to drop its NaN terms.
    if np.issubdtype(total.dtype, np.inexact) and np.isnan(total).any():
        with np.errstate(invalid="ignore"):
            total = np.nansum(values * weights, axis=-1)
    return total


def _skipna_dot_dask(values, weights):
    """:func:`_skipna_dot_numpy` on each chunk along the last axis, then the
    partial sums added up. A NaN product drops out of its chunk's sum, so
    adding the partials gives the skipna sum over the whole axis."""
    import dask.array as da

    # chunks along the axis split to fit both, as da.einsum (behind xr.dot) does
    _, (values, weights) = da.core.unify_chunks(
        values, tuple(range(np.ndim(values))), weights, (np.ndim(values) - 1,)
    )
    dtype = np.result_type(values.dtype, weights.dtype)
    partials = da.map_blocks(
        _skipna_dot_keepdims,
        values,
        weights,
        chunks=values.chunks[:-1] + ((1,) * values.numblocks[-1],),
        dtype=dtype,
        meta=np.array((), dtype=dtype),
    )
    return partials.sum(axis=-1)


def _skipna_dot_keepdims(values, weights):
    return np.expand_dims(np.asarray(_skipna_dot_numpy(values, weights)), -1)
