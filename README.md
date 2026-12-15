## China Space Station Telescope (CSST) Emulator

**[Cite CSST Emulator — papers and BibTeX](docs/source/citation.rst)**

A python package for CSST cosmological emulator.
Pretrained neural networks and Gaussian processes run with NumPy and SciPy.
CAMB is optional for solver calls and out-of-domain fallback.
The details of the training simulation suite **Kun Universe** are available on [readthedoc](https://kunsimulation.readthedocs.io/en/latest/).

The simulation corrections use the following parameter ranges. See the wide bounds below for linear and baseline nonlinear spectra.
| Parameter | Lower Limit | Upper Limit |
| --------- | ----------- | ----------- |
| $\Omega_b$          | 0.04  | 0.06    |
| $\Omega_{cb}$       | 0.24  | 0.40    |
| $H_0$               | 60    | 80      |
| $n_s$               | 0.92  | 1.00    |
| $A_s\times 10^{9}$  | 1.7   | 2.5     |
| $w$                 | -1.3  | -0.7    |
| $w_a$               | -0.5  | 0.5     |
| $\sum M_{\nu}$      | 0     | 0.3     |

Supported statistics include:
1. `PkLin`: Linear matter power spectrum ($0\leq z \leq3$ and $10^{-5}\leq k \leq 100 {\rm\  hMpc^{-1}}$);
2. `Pkmm`: Matter power spectrum ($0\leq z \leq3$ and $0.00628\leq k \leq 10 {\rm\  hMpc^{-1}}$);
3. `Xihm`: Halo-matter cross-correlation function ($0\leq z \leq0.8$ and $10^{-2}\leq r \leq 500 {\rm\ h^{-1}Mpc}$). Now this only supports **7** fixed mass bin: `[13.0, 13.2, 13.4, 13.6, 13.8, 14.0, 14.4, 15.0]`;
4. `Ximm`: Matter-matter correlation function ($0\leq z \leq3$ and $r \geq 10^{-2} {\  h^{-1}\mathrm{Mpc}}$);
5. `Cell`: Lensing convergence power spectrum ($0.5\leq z_s \leq3.0$);
6. comming soon ~~ :).

The accuracy for the matter power spectrum on the whole parameter space is shown as followed:
![The leave-one-out error of non-linear power spectrum for hmcode2020-based emulator.](./test/pic/LeaveOneOutError-Bk-hmcode2020-N129.png)

## Dependence

- `numpy`
- `scipy`
- `CAMB`  [optional]
- `CLASS` [optional]
- `CCL`   [optional]

## Installation

You can install this package via pip:

```bash
pip install git+https://github.com/czymh/csstemu
```


## Usage

You can see the documentation on [readthedocs](https://csst-emulator.readthedocs.io/en/latest) for more details.
Runnable examples are available in [examples](examples/README.md).

### Matter power spectrum routing

- **Wide-domain matter power** supplies the default linear, Halofit and
  HMCode2020 spectra for both cb and total matter, including inside the original
  narrow domain. N3/N1 transfers are ratios of these spectra. Both sigma(R)
  integrals use the corresponding wide linear spectrum. A single linear
  prediction and a shared internal feature are reused until `set_cosmos`.
- **Narrow-domain models** retain the simulation corrections and the
  linear neutrino-to-cb auto-power ratio. The simulation-corrected
  `get_pknl` remains limited to the original calibration domain.
- **CAMB** handles requests outside the applicable domain when fallback is
  enabled. Explicit solver selections remain available.

The wide domain requires $w_0+w_a\le -0.1$ and `0 <= mnu <= 0.6` eV.
The network interpolates directly for `0 < mnu < 0.06` eV, a gap between
training samples with no separate accuracy guarantee. At zero mass N1 and N3
coincide. In low-density cosmologies with a small primordial amplitude,
Halofit can vary rapidly with neutrino mass near 0.05 eV. Check against
CAMB when this region matters for the analysis.

Use `get_sigma8()` for total matter and `get_sigma8_cb()` for cb. The
frozen nonlinear networks reuse a training feature computed with their
original logarithm convention. This internal feature is not a physical
sigma measurement.

The wide bounds are `Omega_b = 0.03–0.07`, `Omega_cb = 0.10–0.90`,
`H0 = 55–91 km/s/Mpc`, `ns = 0.87–1.07`, `10^9 As = 0.5–5.0`,
`w0 = -2–1` and `wa = -3–3`.

See [the matter-power example](examples/example_matter_power.py) for N1/N3 and
cb/total-matter calls.


### Galaxy–matter power

The galaxy calculation evaluates the halo–matter spectrum as
`b P_lin,cb + FFTLog[ξ_hm − b ξ_lin,cb]`. It zero-pads the short-range
residual before transforming it to reduce low-k ringing. The default
radial sampling remains 512 points. This affects `Pgm` and its derived
correlations and lensing observables.

### Finite line-of-sight projection

`GalaxyEmulator.wp(rp, z, pimax=100)` uses Simpson integration on 1000
uniform line-of-sight samples. Increasing `pimax` at fixed sample count
also increases the step size. Small projected separations are especially
sensitive. In a check of three cosmologies at z = 0.5, the default FFTLog
grid gave up to 0.41% sampling error at `pimax=100` and 3.82% at
`pimax=800` (Mpc/h), relative to piecewise integration of the same
interpolated correlation. These examples are not general error bounds.

To check convergence, hold the input correlation and `pimax` fixed and
increase `n_pi` in `CEmulator.emulator.GalaxyStats.compute_projected_correlation`.
The correlation is zero outside its supplied radial grid.
`pimax=None` selects an infinite projection and changes the observable.

## Acknowledgements
Feel free to contact <chyiru@sjtu.edu.cn> if you have any questions.  
