"""Spectral breadth <tau>^2/<tau^2> of the Likhtman-McLeish (2002) relaxation modulus, Eqs. (12)-(14), (19),
without constraint release (c_nu = 0, R = 1). Units: tau_e = 1, G_e = 1; tau_R = Z^2, tau_d(0) = 3 Z^3.
<tau^n> = int s^n G ds / (n! int G ds)."""
import json
import numpy as np
from scipy.integrate import quad
C1, C2, C3, C4, C5 = 1.69, 4.17, -1.55, 2.0, -1.24
def model(Z, Ne=10):
    tdf = 3 * Z**3 * (1 - 2 * C1 / np.sqrt(Z) + C2 / Z + C3 / Z**1.5)
    Gf = 1 - C1 / np.sqrt(Z) + C4 / Z + C5 / Z**1.5
    pstar = max(1, int(np.sqrt(Z / 10)))
    ps = np.arange(1, pstar + 1, 2)
    S = (1 / ps**2).sum()
    estar = (4 * 0.306 / (Z * (1 - 8 * Gf / np.pi**2 * S)))**4          # Eq. (14), tau_e = 1
    tR = Z**2; N = Z * Ne
    # discrete part: (weight, tau) pairs; continuous CLF part handled analytically
    disc = [(0.8 * 8 * Gf / np.pi**2 / p**2, tdf / p**2) for p in ps]
    disc += [(1 / (5 * Z), tR / p**2) for p in range(1, Z)]
    disc += [(1 / Z, tR / (2 * p**2)) for p in range(Z, N + 1)]
    w = np.array([d[0] for d in disc]); t = np.array([d[1] for d in disc])
    def mom(n):                     # int_0^inf s^n G ds / n!
        m = (w * t**(n + 1)).sum()
        m += 0.8 * 0.306 / Z * estar**(-(n + 1.25)) / (n + 1.25)     # CLF: int_{e*}^inf e^{-5/4} e^{-(n+1)} de
        return m
    M0, M1, M2 = mom(0), mom(1), mom(2)
    return dict(Z=Z, tau_df=tdf, Gf=Gf, eps_star=estar, mean_tau_over_tdf=M1 / M0 / tdf, breadth=(M1 / M0)**2 / (M2 / M0),
                frac_eta_reptation=(w[:len(ps)] * t[:len(ps)]).sum() / M0)
out = {}
for Z in (10, 20, 30, 50, 100, 200):
    r = model(Z); out[Z] = r
    print(f"Z={Z:4d}: <tau>^2/<tau^2> = {r['breadth']:.3f}; Var/<tau>^2 = {1/r['breadth']-1:.3f}; reptation share of eta0 = {r['frac_eta_reptation']:.2f}")
# check: without CLF and Rouse terms the formula must give 84/85 for many reptation modes
print('pure Doi-Edwards limit check:', (lambda p: ((p**-6.).sum())**2 / ((p**-4.).sum() * (p**-8.).sum()))(np.arange(1, 2001, 2.)))
json.dump(out, open('lm_breadth.json', 'w'), indent=1)
