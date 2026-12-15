"""Check lazy CAMB range expansion without invoking a Boltzmann solver."""
from types import SimpleNamespace
import numpy as np
from CEmulator.Emulator import Pkmm_CEmulator


def test_range_cache():
    e = Pkmm_CEmulator()
    calls = []

    def solver(z, non_linear, kmax, neutrino_mass_split):
        calls.append((non_linear, neutrino_mass_split, kmax))
        params = SimpleNamespace(Transfer=SimpleNamespace(kmax=kmax))
        interp = SimpleNamespace(P=lambda z, k: np.ones((len(z), len(k))))
        return SimpleNamespace(Params=params, get_matter_power_interpolator=lambda **kw: interp)

    e._get_camb_results_guarded = solver
    e.set_cosmos(H0=70, As=2.1e-9)
    for k in (1, 14, 15, 100, 2):
        e._solver_power('linear', 0., k, False, 'single')
    assert calls == [('mead2020', 'single', 10.), ('mead2020', 'single', 100.)]
    for split in ('single', 'degenerate'):
        for k in (100, 1):
            e._solver_power('halofit', 0., k, True, split)
    assert calls[2:] == [('takahashi', 'single', 100.), ('takahashi', 'degenerate', 100.)]
    e.set_cosmos(H0=71, As=2.1e-9)
    assert not e._solver_cache and e._camb_results_cache is None


def test_explicit_solver_routing():
    e = Pkmm_CEmulator()
    calls = []

    def solver(z, non_linear=None, kmax=10, neutrino_mass_split=None):
        calls.append((non_linear, kmax, neutrino_mass_split))
        interp = SimpleNamespace(P=lambda z, k: np.ones((len(z), len(k))))
        return SimpleNamespace(get_matter_power_interpolator=lambda **kw: interp,
                               transfer_redshifts=[0.], get_sigmaR=lambda **kw: 0.77)

    e.get_camb_results = solver
    e.set_cosmos(H0=92, As=2.1e-9, mnu=.15, fallback_verbose=False)
    assert e._fallback_mode
    previous = e._camb_results_cache
    with np.testing.assert_raises(ValueError):
        e.set_cosmos(H0=94, As=2.1e-9, fallback_to_camb=False)
    assert e._fallback_mode and e._fallback_allowed and not e._fallback_verbose
    assert e._camb_results_cache is previous
    calls.clear()
    kw = dict(z=[0.], k=[1., 100.], neutrino_mass_split='degenerate')
    e.get_pklin(type='CAMB', **kw)
    e.get_pkhalofit(lintype='CAMB', **kw)
    e.get_pkHMCODE2020(lintype='CAMB', **kw)
    assert calls == [(None, 100., 'degenerate'), ('takahashi', 100., 'degenerate'),
                     ('mead2020', 100., 'degenerate')]
    cls = SimpleNamespace(sigma=lambda r, z: .81, sigma_cb=lambda r, z: .82)
    for fn, expected in [(e.get_sigma_z, .81), (e.get_sigma_cb_z, .82)]:
        assert fn(0., 8., type='CLASS', cosmo_class=cls) == expected
        assert fn(0., 8., type='CAMB', camb_results=solver([0.])) == .77
    with np.testing.assert_raises(ValueError):
        e.get_pklin(z=0., k=None)
    e.set_cosmos(H0=70, As=2.1e-9)
    assert not e._fallback_mode and e._camb_results_cache is None


def test_fallback_sigma_guard():
    from CEmulator.Emulator import CEmulatorFallbackError

    def fail(**kwargs):
        raise RuntimeError("solver failure")

    e = Pkmm_CEmulator()
    e.get_camb_results = fail
    with np.testing.assert_raises(CEmulatorFallbackError):
        e.set_cosmos(H0=92, As=None, sigma8=.8, fallback_verbose=False)
    e.set_cosmos(H0=70, As=2.1e-9)
    assert not e._fallback_mode and np.isfinite(e.get_sigma8())


def test_class_cache_selection():
    e = Pkmm_CEmulator()
    e.set_cosmos(H0=70, As=2.1e-9, mnu=.15)
    calls = []

    def solver(kmax, non_linear, neutrino_mass_split):
        calls.append((neutrino_mass_split, non_linear))
        return SimpleNamespace(h=lambda: .7, pk_lin=lambda k, z: 1., pk=lambda k, z: 2.)

    e.get_cosmo_class = solver
    for split in ('single', 'single', 'degenerate'):
        e.get_pklin([0.], [.1], type='CLASS', neutrino_mass_split=split)
    for split in ('degenerate', 'degenerate', 'single'):
        e.get_pkhalofit([0.], [.1], lintype='CLASS', neutrino_mass_split=split)
    assert calls == [('single', None), ('degenerate', None),
                     ('degenerate', 'halofit'), ('single', 'halofit')]
    e.set_cosmos(H0=71, As=2.1e-9)
    assert e._cosmo_class_cache is None


if __name__ == '__main__':
    test_range_cache()
    test_explicit_solver_routing()
    test_fallback_sigma_guard()
    test_class_cache_selection()
