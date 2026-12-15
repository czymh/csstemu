Linear Power Spectrum
=====================


:math:`P_\mathrm{lin}(k)` Emulator
----------------------------------

Use ``get_pklin`` on ``CBaseEmulator`` or ``Pkmm_CEmulator``. The default
model shares its prediction with the nonlinear baselines until the next
``set_cosmos`` call. See :doc:`pkmm` for the parameter bounds.
The detailed usage can be found in the following example.

.. toctree:: 
   :maxdepth: 1

   ./notebook/test-pklin.ipynb


:math:`\sigma_8` Emulator
-------------------------

The physical ``get_sigma8()`` and ``get_sigma8_cb()`` integrate the total
and cb linear spectra at a comoving radius of 8 Mpc/h, respectively.
The nonlinear networks use a separate internal training feature.

Here, we provide a simple example to show how to use the :math:`\sigma_8` emulator and compare the results with :py:exc:`CLASS` and :py:class:`CAMB`.

.. toctree::
   :maxdepth: 1

   ./notebook/test-sigma8.ipynb

