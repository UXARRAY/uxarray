.. currentmodule:: uxarray

==================
Numerical Accuracy
==================

This page summarizes the numerical constants and tolerances that affect results in
UXarray, and the options available to control accuracy.

Unit Sphere
===========

All geometric calculations (face areas, bounds, intersections, zonal means, etc.) are
performed on a unit sphere, so tolerances below are in unit-sphere units. The radius
of the source grid, if present, is stored in :attr:`Grid.sphere_radius` (``1.0`` by
default) and can be used to scale results back to physical units:

.. code-block:: python

    import uxarray as ux

    uxgrid = ux.open_grid("test/meshfiles/mpas/QU/oQU480.231010.nc")
    uxgrid.sphere_radius  # 6371229.0
    areas_m2 = uxgrid.face_areas * uxgrid.sphere_radius**2

Constants
=========

The following constants are defined in ``uxarray/constants.py``:

.. list-table::
   :header-rows: 1
   :widths: 25 25 50

   * - Constant
     - Value
     - Meaning
   * - ``ERROR_TOLERANCE``
     - ``1.0e-8``
     - General absolute tolerance used in geometric comparisons on the unit sphere
       (e.g. coincident nodes, point-in-face tests, near-zero face areas).
       It corresponds to about half of double precision working accuracy.
   * - ``MACHINE_EPSILON``
     - ``2.22e-16``
     - Machine epsilon for ``float64``, used as the tolerance in the most basic
       operations, mainly great-circle arc tests.
   * - ``INT_FILL_VALUE``
     - ``np.iinfo(np.intp).min``
     - Fill value used to pad connectivity arrays, e.g. rows of
       ``face_node_connectivity`` for faces with fewer than ``n_max_face_nodes`` nodes.
       Also available as ``ux.INT_FILL_VALUE``.
   * - ``INT_DTYPE``
     - ``np.intp``
     - Integer type of all connectivity arrays. Also available as ``ux.INT_DTYPE``.

.. code-block:: python

    from uxarray.constants import ERROR_TOLERANCE, INT_FILL_VALUE, MACHINE_EPSILON

``ERROR_TOLERANCE`` is the smallest distance UXarray can reliably resolve. A distance
of ``1.0e-8`` on the unit sphere is about ``5.7e-7`` degrees, or about 6 cm on the
Earth's surface, so features smaller than this cannot be distinguished.

Coincident Nodes
================

When a ``Grid`` is constructed, nodes closer than ``ERROR_TOLERANCE`` (as a straight
line distance on the unit sphere) are treated as the same node. Connectivity is
updated to reference the lowest-indexed node of each group, while the node
coordinates themselves are left unchanged:

.. code-block:: python

    import numpy as np

    node_lon = np.array([0.0, 1.0, 1.0, 0.0, 1.0 + 1e-9, 2.0, 2.0, 1.0])
    node_lat = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0 - 1e-9])
    face_node_connectivity = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])

    uxgrid = ux.Grid.from_topology(node_lon, node_lat, face_node_connectivity)
    uxgrid.face_node_connectivity.values  # [[0, 1, 2, 3], [1, 5, 6, 2]]

To keep the original connectivity, pass ``merge_coincident_nodes=False``:

.. code-block:: python

    uxgrid = ux.open_grid(
        "test/meshfiles/ugrid/outCSne30/outCSne30.ug", merge_coincident_nodes=False
    )

    uxds = ux.open_dataset(
        "test/meshfiles/ugrid/outCSne30/outCSne30.ug",
        "test/meshfiles/ugrid/outCSne30/outCSne30_vortex.nc",
        grid_kwargs={"merge_coincident_nodes": False},
    )

:meth:`Grid.from_structured` accepts a ``tol`` argument in degrees to control which
nodes are considered identical when building a grid from longitude and latitude
coordinates. The default matches nodes within ``ERROR_TOLERANCE``.

Face Areas
==========

Face areas are computed by numerically integrating over each face with a quadrature
rule. :attr:`Grid.face_areas` uses a triangular rule of order 4 and caches the result.
:meth:`Grid.compute_face_areas` and :meth:`Grid.calculate_total_face_area` accept
other settings:

* ``quadrature_rule="triangular"`` supports orders 1, 4, 8, 10 and 12.
* ``quadrature_rule="gaussian"`` supports orders 1 to 10.
* ``latitude_adjusted_area=True`` corrects faces with edges along lines of constant
  latitude, which are otherwise integrated as great-circle arcs.

A higher order is more accurate and more expensive. For example, on the ``outCSne30``
grid the total area differs from :math:`4\pi` by about ``3e-10`` with the default
settings and by about ``6e-14`` with ``quadrature_rule="gaussian", order=4``:

.. code-block:: python

    uxgrid = ux.open_grid("test/meshfiles/ugrid/outCSne30/outCSne30.ug")

    default = uxgrid.calculate_total_face_area()
    gauss = uxgrid.calculate_total_face_area(quadrature_rule="gaussian", order=4)
    areas = uxgrid.compute_face_areas(quadrature_rule="triangular", order=12)

See `Face Area Calculations <area_calc.ipynb>`_ for more examples.

:meth:`Grid.calculate_total_face_area` warns if the total area exceeds the surface
area of the sphere, :math:`4\pi r^2`, by a relative amount of more than ``1e-7``.

Grid Validation
===============

:meth:`Grid.validate` checks a grid for duplicate nodes, connectivity and face areas.
The area check fails if any face area on the unit sphere is within
``ERROR_TOLERANCE`` of zero. On the Earth this is about 0.4 km\ :sup:`2`, so grids
with very small faces (e.g. regional or radar grids) can fail this check even when
all face areas are positive and correct. The duplicate node check warns about nodes
with exactly equal coordinates and can be skipped with ``check_duplicates=False``.

Compensated Arithmetic
======================

Intersection and great-circle arc calculations use error-free transformations and
compensated algorithms (e.g. an accurate cross product) to avoid catastrophic
cancellation in floating point arithmetic. These functions are listed under
:ref:`compensated-arithmetic` in the API reference.
