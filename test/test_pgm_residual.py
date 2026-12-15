"""Low-k galaxy-matter regression against the independent transform study."""
import platform
from unittest.mock import patch

import numpy as np
import scipy
from test_regression_snapshot import COSMOS, GalaxyEmulator, HOD_PARAMS, K_NL, R_PROJ


def test_pgm_residual():
    # Direct spherical integration on the refined grid, then HOD averaging.
    direct = np.array([
        20768.530502650203, 23146.3508499518, 25401.475898785302,
        27353.65462669584, 28776.43802948649, 29405.20692695983,
        28984.934344742804, 27360.07148400654, 24608.085849334526
    ])
    # Frozen 512-point candidate from the jet environment.
    frozen = np.array([
        20772.50112808169, 23146.508365334717, 25401.53430946671,
        27354.003538758523, 28776.905514499525, 29403.533656461022,
        28980.666739802506, 27356.808342523655, 24608.818296201734,
    ])
    versions = (platform.python_version(), np.__version__, scipy.__version__)
    rtol = 1e-12 if versions == ('3.10.21', '2.2.6', '1.15.2') else 1e-6
    e = GalaxyEmulator()
    e.set_cosmos(**COSMOS['c0'])
    e.set_hod('Zheng05', **HOD_PARAMS)
    k = K_NL[:9]
    calc = e._galaxy_calc
    with patch.object(calc, '_compute_pkhm_on_grid', side_effect=RuntimeError('transform failure')):
        with np.testing.assert_raises_regex(RuntimeError, 'transform failure'):
            calc._ensure_z(0.)
    assert all(0. not in slab for slab in calc._z_slabs.values())
    p = e.Pgm(k, 0.)
    np.testing.assert_allclose(p, direct, rtol=5e-4, atol=0)
    np.testing.assert_allclose(p, frozen, rtol=rtol, atol=0)
    np.testing.assert_allclose(e.Pgm(K_NL, 0.)[:9], p, rtol=1e-12, atol=0)
    xi = e.Xigm(R_PROJ, 0.)
    ds = e.DeltaSigma(R_PROJ, 0.)
    for key in ('c1', 'c0'):
        e.set_cosmos(**COSMOS[key])
        e.set_hod('Zheng05', **HOD_PARAMS)
        ds_new = e.DeltaSigma(R_PROJ, 0.)
        xi_new = e.Xigm(R_PROJ, 0.)
        p_new = e.Pgm(k, 0.)
    for actual, expected in [(p_new, p), (xi_new, xi), (ds_new, ds)]:
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)


if __name__ == '__main__':
    test_pgm_residual()
