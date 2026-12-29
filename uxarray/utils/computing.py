"""Compensated floating-point primitives for accurate spherical geometry.

Cross and dot products over nearly-parallel unit vectors suffer catastrophic
cancellation in double precision, which degrades GCA-GCA and constant-latitude
intersections and the point-in-polygon ray test. These ``@njit`` primitives
recover near-double precision using error-free transformations (``two_sum``,
``two_prod``) and compensated algorithms built on them. ``two_prod`` uses a
hardware FMA when one is available (validated bit-exact at import time) and
falls back to the Veltkamp split otherwise, so there is no hard FMA dependency.

.. warning::
    Every primitive here is inlined into ``cache=True`` kernels in other modules. Numba
    stamps a cache entry against the file that *defines* the kernel only,
    so after editing this file those callers keep running the old body from their cache,
    with no warning. pytest clears the cache when this file changes; elsewhere, run
    ``python ci/clean_numba_cache.py`` before testing changes here.

The weighted grid sum at the end of this module, behind
``UxDataArray.weighted_mean``, is plain NumPy and dask rather than ``@njit``.

Python/Numba port of the AccuSphGeom C++ library (EFT tier only; the adaptive
Shewchuk predicate and exact-arithmetic fallback tiers are not ported):

    Chen, H. (2026). Accurate and Robust Algorithms for Spherical Polygon
    Operations. EGUsphere preprint egusphere-2026-636.
    Chen, H. Great Circle Arc Intersection and Constant Latitude Intersection
    on the Sphere. SIAM J. Sci. Comput. https://doi.org/10.1137/25M1737614
    Reference implementation: https://github.com/hongyuchen1030/AccuSphGeom
"""

import math

import numpy as np
import xarray as xr
from numba import njit
from xarray.core.utils import is_duck_dask_array

# Fused multiply-add (FMA) support. ``two_prod`` needs the exact rounding error
# of ``a * b``; with hardware FMA this is ``e = fma(a, b, -p)``, otherwise we
# fall back to the portable Veltkamp split. The LLVM ``fma`` intrinsic is
# validated at import time; if it is unavailable or non-exact, ``_HAS_FMA``
# stays False and the Veltkamp path is used.
try:
    from numba.core import types as _nb_types
    from numba.extending import intrinsic as _nb_intrinsic

    @_nb_intrinsic
    def _fma(typingctx, a, b, c):
        sig = _nb_types.float64(_nb_types.float64, _nb_types.float64, _nb_types.float64)

        def codegen(context, builder, signature, args):
            return builder.fma(*args)

        return sig, codegen

    _FMA_INTRINSIC_OK = True
except Exception:  # noqa: BLE001  # pragma: no cover - toolchain without intrinsic support
    _FMA_INTRINSIC_OK = False


@njit(cache=True, inline="always")
def two_sum(a, b):
    """Knuth's TwoSum: return (s, e) with s = fl(a + b) and s + e = a + b exactly.

    Floating-point addition rounds the mathematical result to the nearest
    representable value. ``two_sum`` captures that rounding error in the
    companion term ``e`` so that ``s + e`` equals the true sum with no
    information lost. The cost is four extra floating-point operations beyond
    the addition itself.

    Parameters
    ----------
    a, b : float
        Input values.

    Returns
    -------
    s : float
        Rounded sum fl(a + b).
    e : float
        Rounding error term; s + e = a + b exactly.

    References
    ----------
    Knuth, D. E. (1997). The Art of Computer Programming, Volume 2:
    Seminumerical Algorithms (3rd ed.). Addison-Wesley, Section 4.2.2,
    Theorem B.
    """
    s = a + b
    bp = s - a
    e = (a - (s - bp)) + (b - bp)
    return s, e


if _FMA_INTRINSIC_OK:

    @njit(cache=True, inline="always")
    def _two_prod_fma(a, b):
        p = a * b
        return p, _fma(a, b, -p)


@njit(cache=True, inline="always")
def _two_prod_veltkamp(a, b):
    """Portable TwoProd via Veltkamp splitting (no FMA dependency).

    Decomposes each operand into a high and low half using the splitting
    constant 2**27 + 1, then reconstructs the exact rounding error from the
    four partial products. Works on every Numba target.
    """
    p = a * b
    factor = 134217729.0  # 2**27 + 1
    a_hi = factor * a - (factor * a - a)
    a_lo = a - a_hi
    b_hi = factor * b - (factor * b - b)
    b_lo = b - b_hi
    e = a_lo * b_lo - (((p - a_hi * b_hi) - a_lo * b_hi) - a_hi * b_lo)
    return p, e


def _validate_fma(n_samples=2000) -> bool:
    """Return True iff the FMA intrinsic compiles and is a bit-exact EFT."""
    if not _FMA_INTRINSIC_OK:
        return False
    try:
        import numpy as _np

        rng = _np.random.default_rng(20260101)
        for _ in range(n_samples):
            a = float(rng.standard_normal() * rng.integers(1, 1 << 20))
            b = float(rng.standard_normal() * rng.integers(1, 1 << 20))
            pf, ef = _two_prod_fma(a, b)
            pv, ev = _two_prod_veltkamp(a, b)
            # Compare the residuals *directly*. Do not compare ``pf + ef``
            # against ``pv + ev``: both sums round straight back to the product
            # (|e| <= ulp(p)/2 by construction), so that predicate collapses to
            # ``pf != pv`` -- a tautology, since both are fl(a*b). The exact
            # residual is unique and representable, so a correct FMA and the
            # Veltkamp split must agree bit-for-bit.
            if pf != pv or ef != ev:
                return False
        return True
    except Exception:  # noqa: BLE001  # pragma: no cover
        return False


_HAS_FMA = _validate_fma()


if _HAS_FMA:

    @njit(cache=True, inline="always")
    def two_prod(a, b):
        """Dekker TwoProd: return (p, e) with p = fl(a*b) and p + e = a*b exactly.

        Uses a single fused multiply-add for the error term on hardware that
        supports it (selected at import time via ``_HAS_FMA``), falling back to
        the portable Veltkamp split otherwise. The FMA path is ~2x faster in the
        compensated geometry kernels and is bit-for-bit identical to the
        Veltkamp result (validated at import).

        Parameters
        ----------
        a, b : float
            Input values.

        Returns
        -------
        p : float
            Rounded product fl(a * b).
        e : float
            Rounding error term; p + e = a * b exactly.

        References
        ----------
        Dekker, T. J. (1971). A floating-point technique for extending the
        available precision. Numerische Mathematik, 18, 224-242.
        https://doi.org/10.1007/BF01397083
        """
        return _two_prod_fma(a, b)

else:  # pragma: no cover - exercised only on FMA-less toolchains

    @njit(cache=True, inline="always")
    def two_prod(a, b):
        """Dekker TwoProd: return (p, e) with p = fl(a*b) and p + e = a*b exactly.

        Portable Veltkamp-split implementation (no FMA available on this
        toolchain/target).

        Parameters
        ----------
        a, b : float
            Input values.

        Returns
        -------
        p : float
            Rounded product fl(a * b).
        e : float
            Rounding error term; p + e = a * b exactly.

        References
        ----------
        Dekker, T. J. (1971). A floating-point technique for extending the
        available precision. Numerische Mathematik, 18, 224-242.
        https://doi.org/10.1007/BF01397083
        """
        return _two_prod_veltkamp(a, b)


@njit(cache=True, inline="always")
def diff_of_products(a, b, c, d):
    """Kahan's accurate a*b - c*d using two_prod and two_sum.

    Naive evaluation of ``a*b - c*d`` loses all significant bits when the two
    products are nearly equal (catastrophic cancellation). This routine
    computes each product exactly via ``two_prod``, subtracts the rounded
    high parts, then folds the residual low parts back in. The result has
    rounding error bounded by one ulp of the true value regardless of
    cancellation.

    This is the core operation that makes cross products accurate: every
    component of ``a x b`` is a difference of two products of exactly this
    form.

    Parameters
    ----------
    a, b, c, d : float
        Input scalars; computes a*b - c*d.

    Returns
    -------
    hi : float
        High-order part of the accurate result.
    lo : float
        Low-order correction term; hi + lo equals the accurate value.

    References
    ----------
    Higham, N. J. (2002). Accuracy and Stability of Numerical Algorithms
    (2nd ed.). Society for Industrial and Applied Mathematics.
    https://doi.org/10.1137/1.9780898718027

    Jeannerod, C.-P., Louvet, N., and Muller, J.-M. (2013). Further analysis
    of Kahan's algorithm for the accurate computation of 2 × 2 determinants.
    Mathematics of Computation, 82, 2245-2264.
    https://doi.org/10.1090/S0025-5718-2013-02679-8
    """
    w, e_w = two_prod(c, d)
    x, e_x = two_prod(a, b)
    s, e_s = two_sum(x, -w)
    lo = e_x + (e_s - e_w)
    return s, lo


@njit(cache=True, inline="always")
def accucross(a0, a1, a2, b0, b1, b2):
    """Accurate cross product a x b returning (hi[3], lo[3]) component pairs.

    Each component of a cross product is a difference of two products — the
    exact form that ``diff_of_products`` handles. This function computes all
    three components that way, returning six scalars such that the
    mathematically exact cross product satisfies ``result[i] = hi[i] + lo[i]``
    for each component. Callers that need single-precision accuracy can use
    the hi parts alone; callers that need the full compensated result add
    hi and lo before further use.

    Parameters
    ----------
    a0, a1, a2 : float
        Components of vector a.
    b0, b1, b2 : float
        Components of vector b.

    Returns
    -------
    x_hi, y_hi, z_hi, x_lo, y_lo, z_lo : float
        High and low parts of each cross-product component.

    References
    ----------
    Chen, H., Ullrich, P. A., Panetta, J., Marsico, D., Hanke, M., Jain, R.,
    Zhang, C., and Jacob, R. L. (2026). Accurate and robust geometric
    algorithms for regridding on the sphere. Geoscientific Model
    Development, 19(14), 6545-6570. https://doi.org/10.5194/gmd-19-6545-2026
    """
    x_hi, x_lo = diff_of_products(a1, b2, a2, b1)
    y_hi, y_lo = diff_of_products(a2, b0, a0, b2)
    z_hi, z_lo = diff_of_products(a0, b1, a1, b0)
    return x_hi, y_hi, z_hi, x_lo, y_lo, z_lo


@njit(cache=True, inline="always")
def _cdp8(
    a0,
    a1,
    a2,
    a3,
    a4,
    a5,
    a6,
    a7,
    b0,
    b1,
    b2,
    b3,
    b4,
    b5,
    b6,
    b7,
):
    """Compensated sum of 8 exact products: Σ ai*bi, i=0..7.

    Uses ``two_prod`` + ``two_sum`` accumulation (Ogita-Rump-Oishi style)
    so the result has error bounded by one ulp of the true value regardless
    of cancellation in intermediate sums.
    """
    s, lo = two_prod(a0, b0)
    p, e = two_prod(a1, b1)
    s2, e2 = two_sum(s, p)
    lo += e + e2
    s = s2
    p, e = two_prod(a2, b2)
    s2, e2 = two_sum(s, p)
    lo += e + e2
    s = s2
    p, e = two_prod(a3, b3)
    s2, e2 = two_sum(s, p)
    lo += e + e2
    s = s2
    p, e = two_prod(a4, b4)
    s2, e2 = two_sum(s, p)
    lo += e + e2
    s = s2
    p, e = two_prod(a5, b5)
    s2, e2 = two_sum(s, p)
    lo += e + e2
    s = s2
    p, e = two_prod(a6, b6)
    s2, e2 = two_sum(s, p)
    lo += e + e2
    s = s2
    p, e = two_prod(a7, b7)
    s2, e2 = two_sum(s, p)
    lo += e + e2
    s = s2
    return s, lo


@njit(cache=True, inline="always")
def _accucross3(a, b):
    """``a x b`` via :func:`accucross`, for 3-tuples, returned as ``(hi, lo)`` 3-tuples."""
    x, y, z, lx, ly, lz = accucross(a[0], a[1], a[2], b[0], b[1], b[2])
    return (x, y, z), (lx, ly, lz)


@njit(cache=True, inline="always")
def _normal_dot(n, nl, q):
    """Compensated dot ``(n + nl) . q`` of a ``(hi, lo)`` normal with a plain vector.

    This is the second half of ``_orient3d_on_sphere_value``, split out so
    that callers holding a normal that is invariant across many queries can
    compute the cross product once and reuse it, paying only this dot per
    query.

    Keeps the normal's ``hi``/``lo`` parts separate through the dot product
    (via ``_cdp8``, treating this as a 6-term compensated sum with two
    zero-padded terms) instead of collapsing each component to a single float
    first -- ``fl(n + nl)`` typically just rounds back to ``n``, discarding
    the compensated cross product's extra precision before it is used.
    """
    s, lo = _cdp8(
        q[0],
        q[0],
        q[1],
        q[1],
        q[2],
        q[2],
        0.0,
        0.0,
        n[0],
        nl[0],
        n[1],
        nl[1],
        n[2],
        nl[2],
        0.0,
        0.0,
    )
    return s + lo


@njit(cache=True, inline="always")
def _dot_hilo(a, al, b, bl):
    """Dot product ``(a + al) . (b + bl)`` of two compensated 3-vectors.

    ``a``/``b`` are the ``hi`` parts and ``al``/``bl`` the ``lo`` parts, as
    returned by :func:`_accucross3`. The ``hi . hi`` and ``lo(a) . hi(b)``
    terms go through the compensated ``_cdp8`` sum; ``hi(a) . lo(b)`` is
    added in plain arithmetic and the ``lo . lo`` term, O(eps^2), is dropped.
    """
    return _normal_dot(a, al, b) + (a[0] * bl[0] + a[1] * bl[1] + a[2] * bl[2])


@njit(cache=True, inline="always")
def accucross_pair(
    ax_hi,
    ay_hi,
    az_hi,
    ax_lo,
    ay_lo,
    az_lo,
    bx_hi,
    by_hi,
    bz_hi,
    bx_lo,
    by_lo,
    bz_lo,
):
    """Compensated cross product of two compensated vectors.

    Computes (a_hi + a_lo) × (b_hi + b_lo) using a compensated 8-term dot
    product for each component, matching the two-argument ``accucross`` overload
    in the AccuSphGeom C++ library.  This is more accurate than collapsing
    (hi, lo) to a single float before the cross product.

    Parameters
    ----------
    ax_hi, ay_hi, az_hi : float
        High parts of vector a.
    ax_lo, ay_lo, az_lo : float
        Low  parts of vector a (rounding residuals from a prior compensated operation).
    bx_hi, by_hi, bz_hi : float
        High parts of vector b.
    bx_lo, by_lo, bz_lo : float
        Low  parts of vector b.

    Returns
    -------
    x_hi, y_hi, z_hi, x_lo, y_lo, z_lo : float
        Compensated cross-product components.

    References
    ----------
    Chen, H., Ullrich, P. A., Panetta, J., Marsico, D., Hanke, M., Jain, R.,
    Zhang, C., and Jacob, R. L. (2026). Accurate and robust geometric
    algorithms for regridding on the sphere. Geoscientific Model
    Development, 19(14), 6545-6570. https://doi.org/10.5194/gmd-19-6545-2026
    """
    # x = (ay*bz) - (az*by), expanded over all four hi/lo cross-terms
    x_hi, x_lo = _cdp8(
        ay_hi,
        ay_hi,
        ay_lo,
        ay_lo,
        -az_hi,
        -az_hi,
        -az_lo,
        -az_lo,
        bz_hi,
        bz_lo,
        bz_hi,
        bz_lo,
        by_hi,
        by_lo,
        by_hi,
        by_lo,
    )
    # y = (az*bx) - (ax*bz)
    y_hi, y_lo = _cdp8(
        az_hi,
        az_hi,
        az_lo,
        az_lo,
        -ax_hi,
        -ax_hi,
        -ax_lo,
        -ax_lo,
        bx_hi,
        bx_lo,
        bx_hi,
        bx_lo,
        bz_hi,
        bz_lo,
        bz_hi,
        bz_lo,
    )
    # z = (ax*by) - (ay*bx)
    z_hi, z_lo = _cdp8(
        ax_hi,
        ax_hi,
        ax_lo,
        ax_lo,
        -ay_hi,
        -ay_hi,
        -ay_lo,
        -ay_lo,
        by_hi,
        by_lo,
        by_hi,
        by_lo,
        bx_hi,
        bx_lo,
        bx_hi,
        bx_lo,
    )
    return x_hi, y_hi, z_hi, x_lo, y_lo, z_lo


# Compensated dot products and sum-of-squares, fixed small sizes (Numba does not
# support generic runtime-length accumulations inside @njit).


@njit(cache=True, inline="always")
def _cdp2(a0, b0, a1, b1):
    """Compensated dot product of 2 pairs: a0*b0 + a1*b1."""
    s, lo = two_prod(a0, b0)
    p, e = two_prod(a1, b1)
    s2, e2 = two_sum(s, p)
    lo += e + e2
    return s2, lo


@njit(cache=True, inline="always")
def _cdp4(a0, b0, a1, b1, a2, b2, a3, b3):
    """Compensated dot product of 4 pairs: Σ ai*bi, i=0..3."""
    s, lo = two_prod(a0, b0)
    p, e = two_prod(a1, b1)
    s2, e2 = two_sum(s, p)
    lo += e + e2
    s = s2
    p, e = two_prod(a2, b2)
    s2, e2 = two_sum(s, p)
    lo += e + e2
    s = s2
    p, e = two_prod(a3, b3)
    s2, e2 = two_sum(s, p)
    lo += e + e2
    return s2, lo


@njit(cache=True, inline="always")
def _fast_two_sum(a, b):
    """Fast TwoSum: (x, y) with x = fl(a + b), x + y = a + b exactly.

    Requires ``|a| >= |b|`` (or ``a == 0``) for the error term to be exact —
    the callers here satisfy this because ``a`` is a running non-negative sum.
    """
    x = a + b
    return x, (a - x) + b


@njit(cache=True, inline="always")
def _sum_non_neg(a_hi, a_lo, b_hi, b_lo):
    """Add two non-negative compensated values (mirrors accusphgeom ``sum_non_neg``)."""
    hh, h = two_sum(a_hi, b_hi)
    d = h + (a_lo + b_lo)
    return _fast_two_sum(hh, d)


@njit(cache=True, inline="always")
def _sum_of_squares_c(hi, lo):
    """Compensated squared norm ``Σ (hi[i] + lo[i])²`` of a compensated vector.

    Faithful port of ``sum_of_squares_c<T, N>`` from
    accusphgeom/numeric/eft.hpp: a compensated ``Σ hi²`` plus the cross-term
    correction ``2·Σ hi·li``.

    Parameters
    ----------
    hi, lo : tuple of float
        Equal-length tuples of the high and low parts of each vector component.
        Numba specializes this per tuple length at compile time and keeps the
        tuples register-resident (no allocation) — the direct analog of the C++
        template. Used for both nx²+ny² (denominator) and nx²+ny²+nz² (|n|²).

    Returns
    -------
    tuple of float
        The compensated squared norm as a ``(hi, lo)`` pair.
    """
    n = len(hi)
    s_hi = 0.0
    s_lo = 0.0
    for i in range(n):  # compensated Σ hi²
        ph, pl = two_prod(hi[i], hi[i])
        s_hi, s_lo = _sum_non_neg(s_hi, s_lo, ph, pl)
    r_hi, r_lo = two_prod(hi[0], lo[0])  # accurate Σ hi·li
    for i in range(1, n):
        p, e = two_prod(hi[i], lo[i])
        r_hi, e2 = two_sum(r_hi, p)
        r_lo += e + e2
    return _fast_two_sum(s_hi, (2.0 * (r_hi + r_lo)) + s_lo)


@njit(cache=True, inline="always", error_model="numpy")
def acc_sqrt_re(value, error=0.0):
    """Accurate square root: return (root, correction) s.t. root+correction ≈ sqrt(value+error).

    Mirrors accusphgeom::numeric::acc_sqrt_re from eft.hpp.  Computes
    root = fl(sqrt(value)), measures the rounding error of root*root via
    two_prod, then recovers a correction term from the residual.  When
    ``error`` is provided (e.g. the ``lo`` half of a compensated sum),
    it is folded into the residual so the correction accounts for the
    full compensated input.

    Parameters
    ----------
    value : float
        Non-negative scalar (the ``hi`` part of a compensated value).
    error : float, optional
        Low-order correction to ``value`` (default 0.0).

    Returns
    -------
    root : float
        Rounded sqrt, fl(sqrt(value)).
    correction : float
        Additive correction; root + correction ≈ sqrt(value + error) to ~1 ulp.

    References
    ----------
    Rump, S. M. (2023). Fast and accurate computation of the Euclidean norm
    of a vector. Japan Journal of Industrial and Applied Mathematics, 40.
    https://doi.org/10.1007/s13160-023-00593-8
    """
    # Branch-free, matching AccuSphGeom acc_sqrt_re exactly. Negative value
    # yields nan via math.sqrt and root==0 yields nan via the 0/0 correction,
    # both under error_model="numpy"; the isfinite mask in the status layer
    # rejects such candidates.
    root = math.sqrt(value)
    sq_hi, sq_lo = two_prod(root, root)
    # Residual accumulation order matches AccuSphGeom acc_sqrt_re exactly:
    # (value - square.hi) - square.lo + error.
    residual = (value - sq_hi) - sq_lo + error
    correction = residual / (2.0 * root)
    return root, correction


# Weighted sum over a grid dimension

# dtype kinds einsum contracts: bool, integer, float and complex
_EINSUM_KINDS = frozenset("biufc")


def _weighted_grid_sum(data, weights, dim):
    """Sum of ``data * weights`` over ``dim``, skipping products that are NaN.

    Gives the result of ``(data * weights).sum(dim)``, whose default skipna
    drops a product that is NaN: one with a NaN factor, or ``0 * inf``. It
    contracts with ``einsum`` instead, so it holds no product of ``data`` and
    ``weights`` unless a block holds a NaN product.
    """
    if data.dtype.kind not in _EINSUM_KINDS or weights.dtype.kind not in _EINSUM_KINDS:
        # e.g. timedelta64, which einsum cannot contract: the product it is
        return (data * weights).sum(dim)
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


def _sum_dtype(values_dtype, weights_dtype):
    """dtype of ``(values * weights).sum()``. ``np.sum`` widens bool and
    integers narrower than the default integer, where ``einsum`` would add
    up in the dtype of the product, so that bool ``or``s and int16 wraps."""
    product = np.result_type(values_dtype, weights_dtype)
    return np.zeros(1, dtype=product).sum().dtype


def _skipna_dot_numpy(values, weights):
    dtype = _sum_dtype(values.dtype, weights.dtype)
    # einsum adds up term after term, so its error grows with the length of the
    # axis, unlike the pairwise sum of np.sum. Narrow floats add up in float64
    # instead (buffered by einsum, not copied) and round back once at the end.
    accumulate = np.promote_types(dtype, np.float64) if dtype.kind in "fc" else dtype
    total = np.einsum("...i,i->...", values, weights, dtype=accumulate)
    total = np.asarray(total).astype(dtype, copy=False)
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
    dtype = _sum_dtype(values.dtype, weights.dtype)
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
