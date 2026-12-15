Matter Power Spectrum
=====================

Choosing a spectrum in 2.3.0
----------------------------

Use ``get_pkhalofit`` or ``get_pkHMCODE2020`` for the wide-domain CAMB
emulations. For simulation-calibrated spectra, use ``get_pknl`` with
``nltype='halofit'`` or ``nltype='hmcode2020'``. Each correction was
refitted to its own single-massive-neutrino cb baseline. Set ``Pcb=True``
for cold dark matter plus baryons or ``False`` for total matter.

The wide domain covers Omega_b 0.03–0.07, Omega_cb 0.10–0.90,
H0 55–91 km/s/Mpc, ns 0.87–1.07, 10^9 As 0.5–5, w0 −2–1,
wa −3–3 and total neutrino mass 0–0.6 eV, with w0 + wa <= −0.1.
Masses between 0 and 0.06 eV are interpolated across a training gap.
Check this interval with CAMB when it matters for your analysis.

Outside the :ref:`simulation domain <cosmology-table>`, ``get_pknl``
falls back to CAMB without the simulation correction. The baseline
methods use CAMB outside the wide domain. Install CAMB for fallback
or pass ``fallback_to_camb=False`` to ``set_cosmos`` to reject such requests.

Quick Usage
-----------

To use the package, you need add the code directory to your Python path:

.. code-block:: python

   import numpy as np
   from CEmulator.Emulator import Pkmm_CEmulator

Firstly, you need to create an object of the class :py:class:`CEmulator`:

.. code-block:: python

   csstemu = Pkmm_CEmulator()

.. note:: 
   By default, the emulator outputs results under the cosmology with single massive neutrino component if :py:class:`mnu != 0`. 
   If you want to use the cosmology with three degenerate massive neutrino components, you need to set the :py:class:`neutrino_mass_split = 'degenerate'` through:
   
   .. code-block:: python

      csstemu = Pkmm_CEmulator(neutrino_mass_split='degenerate')
   

   Then the emulator will output results under the cosmology with three degenerate massive neutrino components.
   You can also obtain the matter power spectrum transfer function from :py:class:`single` to :py:class:`degenerate` by using :py:class:`Tkmm_CEmulator`.


Then set the cosmologies you want to use:

.. code-block:: python

   csstemu.set_cosmos(Omegab=Omegab, Omegac=Omegac, H0=h0*100,
                      ns=n_s, As=A_s, w=w0, 
                      wa=wa, mnu=m_nu)

Pass scalar parameters for one cosmology. Use Omegac = Omegacb - Omegab.
Finally, you can predict the :py:class:`cb` matter power spectrum:

.. code-block:: python
   
   zlist = np.array([0.0, 1.5, 3.0])
   klist = np.logspace(-2, 1, 100)
   pkcb = csstemu.get_pknl(z=zlist, k=klist, Pcb=True, lintype='Emulator', nltype='hmcode2020')

Or you can obtain the :py:class:`tot` matter power spectrum through set :py:class:`Pcb=False`:

.. code-block:: python
   
   pkmm = csstemu.get_pknl(z=zlist, k=klist, Pcb=False, lintype='Emulator', nltype='hmcode2020')

This output only needs :py:class:`numpy` and :py:class:`scipy` to run.
If you have installed the :py:class:`CLASS` or :py:class:`CAMB` package, you can also use directly get the results from the traditional Boltzmann code:

.. code-block:: python

   camb_results = csstemu.get_camb_results(z=zlist, kmax=10.0, non_linear='mead2020')
   pkfunc = camb_results.get_matter_power_interpolator(nonlinear=True,
                                                      hubble_units=True, k_hunit=True,
                                                      var1='delta_nonu', var2='delta_nonu')
   pkcbhm20 = pkfunc.P(zlist, klist)   
   pkfunc = camb_results.get_matter_power_interpolator(nonlinear=True,
                                                      hubble_units=True, k_hunit=True,
                                                      var1='delta_tot', var2='delta_tot')
   pkmmhm20 = pkfunc.P(zlist, klist)
   
Then compare the results:

.. code-block:: python

   gridp = plt.GridSpec(2, 1, hspace=0.05)
   with plt.style.context('article'):
      ax0 = plt.subplot(gridp[0,0])
      for iz in range(len(zlist)):
         l1, = plt.plot(klist, pkcb[iz], label=r'$z=%.0f$'%(zlist[iz]))
         l2, = plt.plot(klist, pkcbhm20[iz], 'k:', lw=2.0)
      leg1 = plt.legend([l1, l2], ['Emulator', 'HMCODE-2020'], loc=0, frameon=False)
      leg2 = plt.legend(loc=3, frameon=False)
      ax0.add_artist(leg1)
      plt.grid(True)
      plt.ylabel(r'$P_{\rm cb}(k)\, [h^{-3}\,{\rm Mpc}^3]$')
      plt.xscale('log')
      plt.yscale('log')
      plt.ylim(2e-1, 9e4)
      ax0.set_xticklabels([])
      ax1 = plt.subplot(gridp[1,0])
      for iz in range(len(zlist)):
         l1, = plt.plot(klist, pkcb[iz]/pkcbhm20[iz], label=r'$z=%.0f$'%(zlist[iz]))
      plt.ylabel(r'$P_{\rm cb}^{\rm Emu}/P_{\rm cb}^{\rm HMCODE-2020}$')
      plt.xlabel(r'$k\, [h\,{\rm Mpc}^{-1}]$')
      plt.xscale('log')
      plt.ylim(0.9401, 1.0599)
      plt.grid(True)

.. image:: ./pic/pkcb-compare-hmcode2020.png
   :alt: Comparison of the cb matter power spectrum between the emulator and HMCODE2020
   :width: 75%

For further usage, please refer to the `API documentation <api.html>`_.
You can also get more examples from the `example notebooks <https://github.com/czymh/csstemu/blob/master/examples/pkmm.ipynb>`_.

Notebook Example
----------------

Here, we show some examples to use the :py:class:`Pkmm_CEmulator` class in the `Jupyter notebook <https://github.com/czymh/csstemu/blob/master/examples/pkmm.ipynb>`_.

.. toctree::
   :maxdepth: 1

   ./notebook/test-pkmm.ipynb


Accuracy
--------

For 2.3.0 the maximum pointwise standard deviation of the fractional
residual across the 129 training simulations is 0.2292% for Halofit and
0.1576% for HMCode2020 (N1 cb, 12 redshifts, native grid up to 10 h/Mpc).
These are in-sample diagnostics. The historical leave-one-out figure
below predates the 2.3.0 calibration.

.. image:: ./pic/LeaveOneOutError-Bk-hmcode2020-N129.png
   :alt: Leave-One-Out accuracy for cb matter power spectrum
   :width: 75%

