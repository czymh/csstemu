"""Evaluate linear and nonlinear cb/mm power on one emulator instance."""
import numpy as np

from CEmulator.Emulator import Pkmm_CEmulator


def main():
    emu = Pkmm_CEmulator()
    # Omega_cb = Omega_b + Omega_c = 0.499.
    emu.set_cosmos(Omegab=0.049, Omegac=0.45, H0=67.66, As=2.1e-9,
                   mnu=0.15, fallback_to_camb=False)
    z = [0., 0.5, 1.]
    k = np.logspace(-3, 1, 100)  # h/Mpc
    for name, predict in (('linear', emu.get_pklin), ('Halofit', emu.get_pkhalofit),
                          ('HMCode2020', emu.get_pkHMCODE2020)):
        for split in ('single', 'degenerate'):
            for cb in (True, False):
                power = predict(z=z, k=k, Pcb=cb, neutrino_mass_split=split)
                print(name, split, 'cb' if cb else 'mm', power.shape)


if __name__ == '__main__':
    main()
