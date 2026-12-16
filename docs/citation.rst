.. currentmodule:: uxarray

.. _citation:

How to Cite UXarray
===================

Cite the version you used
-------------------------

If you ran UXarray code to produce your results, cite the version you used, or at
least state the version in your text. Each release has its own DOI on Zenodo. To find
it, go to `all versions
<https://zenodo.org/search?q=parent.id%3A5655065&f=allversions%3Atrue&l=list&p=1&s=10&sort=version>`_,
open the version you want to cite, and check the "Details" section on the right
sidebar for its DOI and publication date.

Zenodo lists the individual creators of each release, and its BibTeX export
(below) uses those names. An older plain-text format that names the organization
as author is kept here as an optional project example of how to fill in the fields:

**UXarray Organization. (Year).
UXarray (version \<version\>) [Software].
Project Raijin & Project SEATS. doi:10.5281/zenodo.<doi-part-per-version>.**

For example, for version 2025.06.0, which Zenodo dates June 27, 2025:

**UXarray Organization. (2025).
UXarray (version 2025.06.0) [Software].
Project Raijin & Project SEATS. doi:10.5281/zenodo.15757812.**

BibTeX
~~~~~~

If you use LaTeX, you can copy a BibTeX entry instead. Zenodo generates one for
every version at ``https://zenodo.org/records/<record-id>/export/bibtex``, where
``<record-id>`` is the number at the end of the version's DOI. For version 2025.06.0:

.. code-block:: bibtex

   @software{chen_2025_15757812,
     author    = {Chen, Amber and Chen, Hongyu and Chmielowiec, Philip and
                  Clyne, John and Eroglu, Orhan and Franda, Ian and
                  Jacob, Robert and Jain, Rajeev and Medeiros, Brian and
                  Sizemore, Michaela and Tam, Rachel and Ullrich, Paul and
                  Zacharias, Anissa and Zarzycki, Colin and Zedwick, Aaron},
     title     = {uxarray},
     month     = jun,
     year      = 2025,
     publisher = {Zenodo},
     version   = {v2025.06.0},
     doi       = {10.5281/zenodo.15757812},
     url       = {https://doi.org/10.5281/zenodo.15757812},
   }

The ``@software`` entry type needs a style that supports it, such as biblatex. With
classic BibTeX styles, use ``@misc`` and put the version in ``note``:

.. code-block:: bibtex

   @misc{chen_2025_15757812,
     author    = {Chen, Amber and Chen, Hongyu and Chmielowiec, Philip and
                  Clyne, John and Eroglu, Orhan and Franda, Ian and
                  Jacob, Robert and Jain, Rajeev and Medeiros, Brian and
                  Sizemore, Michaela and Tam, Rachel and Ullrich, Paul and
                  Zacharias, Anissa and Zarzycki, Colin and Zedwick, Aaron},
     title     = {uxarray},
     year      = 2025,
     publisher = {Zenodo},
     note      = {Version v2025.06.0},
     doi       = {10.5281/zenodo.15757812},
     url       = {https://doi.org/10.5281/zenodo.15757812},
   }

Use the entry Zenodo generates for the version you used, since the version and DOI
are specific to each release.

Cite all versions
-----------------

For general references to UXarray as a project, for example in a review of software
packages, you can cite all versions by using the DOI `10.5281/zenodo.5655065
<https://doi.org/10.5281/zenodo.5655065>`_. This DOI represents all versions, and it will
always resolve to the latest one. `Read more <https://zenodo.org/help/versioning>`_.

.. admonition:: Algorithm-Level Citations

   Several algorithms in UXarray (e.g., spherical geometry, regridding, etc.)
   implement methods from peer-reviewed publications. Citing them, in addition to
   or instead of citing UXarray as a software tool via Zenodo, may be needed in
   your case. Please visit our :doc:`Algorithm-Level Citations <citations-for-algorithms>`
   page for detailed information and the list of our publications.

.. toctree::
   :hidden:

   citations-for-algorithms
