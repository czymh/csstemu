"""Exercise the public wide-domain matter spectra and shared cache."""
import json
from pathlib import Path

import numpy as np

from CEmulator.Emulator import Pkmm_CEmulator, Tkmm_CEmulator


def test_wide_spectra_share_cache():
    emu = Pkmm_CEmulator()
    params = dict(Omegab=0.049, Omegac=0.45, H0=67.66, As=2.1e-9,
                  mnu=0.15, fallback_to_camb=False)
    emu.set_cosmos(**params)
    assert not emu._fallback_mode
    kw = dict(z=[0., 0.5, 1.], k=np.logspace(-3, 1, 11))
    linear = emu.get_pklin(**kw)
    cache = emu._wide_matter
    stored_linear = cache.spectra['linear']
    assert cache.sigma_feature is None
    for method in (emu.get_pkhalofit, emu.get_pkHMCODE2020):
        for cb in (True, False):
            for split in ('single', 'degenerate'):
                power = method(**kw, Pcb=cb, neutrino_mass_split=split)
                assert power.shape == (3, 11)
                assert np.isfinite(power).all() and (power > 0).all()
        if method == emu.get_pkhalofit:
            sigma_feature = cache.sigma_feature
    assert emu._wide_matter is cache
    assert cache.spectra['linear'] is stored_linear
    assert cache.sigma_feature is sigma_feature
    emu.set_cosmos(**dict(params, As=2.2e-9))
    assert emu._wide_matter is None
    assert not np.allclose(emu.get_pklin(**kw), linear)


def test_mass_interpolation_and_transfer():
    e = Pkmm_CEmulator()
    tk = Tkmm_CEmulator()
    kw = dict(z=[0., 0.5, 1., 3.], k=np.logspace(-3, 1, 17))
    for mass in (0., 1e-4, .01, .03, .05999, .06, .6):
        params = dict(Omegac=.45, As=2.1e-9, mnu=mass, fallback_to_camb=False)
        e.set_cosmos(**params)
        tk.set_cosmos(**params)
        for name, method in [('linear', e.get_pklin), ('halofit', e.get_pkhalofit),
                             ('hmcode2020', e.get_pkHMCODE2020)]:
            for cb in (False, True):
                n1 = method(**kw, Pcb=cb, neutrino_mass_split='single')
                n3 = method(**kw, Pcb=cb, neutrino_mass_split='degenerate')
                assert np.all(np.isfinite(n1)) and np.all(n1 > 0)
                assert np.all(np.isfinite(n3)) and np.all(n3 > 0)
                np.testing.assert_allclose(tk.get_Tk(**kw, Pcb=cb, Tk_type=name),
                                           n3/n1, rtol=1e-12)
                if mass == 0:
                    np.testing.assert_array_equal(n1, n3)
        assert e._wide_matter.theta[-1] == mass
        assert not e._fallback_mode and not tk._fallback_mode
    e.set_cosmos(Omegac=.45, As=2.1e-9, w=-1, wa=.9, mnu=.03, fallback_to_camb=False)
    with np.testing.assert_raises(ValueError):
        e.get_pknl(**kw)
    target = e.get_sigma8()
    e.set_cosmos(Omegac=.45, sigma8=target, w=-1, wa=.9, mnu=.03, fallback_to_camb=False)
    assert abs(e.get_sigma8() - target) < 1e-4


def test_wide_sigma_integrals():
    k = np.logspace(-4.99, 1.99, 1000)
    x = 8*k
    window = 3*(np.sin(x)-x*np.cos(x))/x**3
    integrate = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    for split in ('single', 'degenerate'):
        e = Pkmm_CEmulator(neutrino_mass_split=split)
        e.set_cosmos(Omegac=.75, As=2.1e-9, mnu=.15, fallback_to_camb=False)
        for cb, method in [(True, e.get_sigma8_cb), (False, e.get_sigma8)]:
            p = e.get_pklin(0, k, Pcb=cb)[0]
            ref = np.sqrt(integrate(p*k**3*window**2/(2*np.pi**2), np.log(k)))
            np.testing.assert_allclose(method(), ref, rtol=1e-12)
        if split == 'single':
            np.testing.assert_allclose([e.get_sigma8_cb(), e.get_sigma8()],
                                       [1.3316969509663457, 1.327709755985409], rtol=1e-7)


def test_fftlog_power_law_tails():
    e = Pkmm_CEmulator()
    e.set_cosmos(As=2.1e-9, mnu=.03)
    for k in ([1e-7, 1e-6, 1e-5], [100., 1000., 10000.]):
        logp = np.log(e.get_pklin([0., 1.], k))
        np.testing.assert_allclose(np.diff(logp, n=2, axis=1), 0, atol=1e-11)
    with np.testing.assert_raises(ValueError):
        e.get_pklin(0., [0., .1])


def test_frozen_channels():
    """Compare all channels to experimental exports sampled with FITPACK."""
    ref = json.loads(Path(__file__).with_name('frozen_wide.json').read_text())
    ob, ocb, h0, ns, amp, w, wa, mass = ref['theta']
    e = Pkmm_CEmulator()
    e.set_cosmos(Omegab=ob, Omegac=ocb-ob, H0=h0, ns=ns, As=amp*1e-9,
                 w=w, wa=wa, mnu=mass, fallback_to_camb=False)
    for model, fn in [('linear', e.get_pklin), ('halofit', e.get_pkhalofit),
                      ('hmcode', e.get_pkHMCODE2020)]:
        for split in ('single', 'degenerate'):
            for species in ('cb', 'mm'):
                key = f'{model}_{split}_{species}'
                p = fn(ref['z'], ref['k'], Pcb=species == 'cb', neutrino_mass_split=split)
                np.testing.assert_allclose(p, ref['power'][key], rtol=1e-12, atol=0, err_msg=key)


def test_sigma_after_cosmology_change():
    k = np.logspace(-4.99, 1.99, 1000)
    radii = np.array([2., 8., 12.])
    x = radii[:, None]*k
    window = 3*(np.sin(x)-x*np.cos(x))/x**3
    integrate = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    for split in ('single', 'degenerate'):
        e = Pkmm_CEmulator(neutrino_mass_split=split)
        for oc in (.26, .45, .75, .26):
            e.set_cosmos(Omegac=oc, As=2.1e-9, mnu=.15, fallback_to_camb=False)
            for cb, fn in [(True, e.get_sigma_cb_z), (False, e.get_sigma_z)]:
                for z in (0., .375, 1.):
                    p = e.get_pklin(z, k, Pcb=cb)[0]
                    ref = np.sqrt(integrate(p*k**3*window**2, np.log(k), axis=-1)/(2*np.pi**2))
                    np.testing.assert_allclose(fn(z, radii), ref, rtol=1e-12, atol=0)


def test_domain_boundaries():
    e = Pkmm_CEmulator()
    params = dict(Omegac=.45, As=2.1e-9, w=-1., fallback_to_camb=False)
    for wa in (.9-1e-10, .9):
        e.set_cosmos(wa=wa, **params)
        assert not e._fallback_mode
        for method in (e.get_pknl, e.get_pknl_extrp):
            with np.testing.assert_raises_regex(ValueError, 'simulation correction'):
                method(0., [.1, 1.])
    with np.testing.assert_raises_regex(ValueError, 'wide matter'):
        e.set_cosmos(wa=.9+1e-10, **params)


def test_lazy_domain_check():
    from CEmulator.emulator.WideMatter import _bounds, _weights, supports

    _bounds.cache_clear()
    _weights.cache_clear()
    theta = np.array([.049, .499, 70., .96, 2.1, -1., 0., .15])
    assert supports(theta)
    theta[2] = 92.
    assert not supports(theta)
    assert _weights.cache_info().currsize == 0
    assert _bounds.cache_info().misses == 1
    np.testing.assert_array_equal(_bounds(), _weights('linear')['cosmology_bounds'])


if __name__ == '__main__':
    test_wide_spectra_share_cache()
    test_mass_interpolation_and_transfer()
    test_wide_sigma_integrals()
    test_fftlog_power_law_tails()
    test_frozen_channels()
    test_sigma_after_cosmology_change()
    test_domain_boundaries()
    test_lazy_domain_check()
