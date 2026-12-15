"""Regression checks for halo exclusion after mass differencing."""
import numpy as np
from test_regression_snapshot import COSMOS, M_GRID, R_GRID, Z_LOW
from CEmulator.Emulator import Xihh_CEmulator


def test_mass_exclusion():
    e = Xihh_CEmulator()
    for name, i, j, iz, expected in [('c1', 2, 11, 0, .81330), ('c2', 4, 11, 2, 1.91950)]:
        e.set_cosmos(**COSMOS[name])
        m = M_GRID[[i, j]]
        xi = e.get_xihh_mass(z=Z_LOW[iz], r=R_GRID, M1=m, M2=m)
        assert np.isfinite(xi).all() and xi.min() >= -1.
        np.testing.assert_allclose(xi, xi.swapaxes(0, 1), atol=1e-8)
        np.testing.assert_allclose(xi[0, 1, 0, 7], expected, atol=1e-4)


if __name__ == '__main__':
    test_mass_exclusion()
