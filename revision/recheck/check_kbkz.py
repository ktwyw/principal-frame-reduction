"""Independent check of the K-BKZ results (Eq. 40, Sec. V D; Sec. S3) by direct quadrature.
(1) Two-mode spectrum (eta_k/eta0, tau_k) = (0.5, 0.2), (0.5, 1.8), a = 0.2: the coefficient of eps^4 in
    eta_P1 - eta_[P1] extrapolates to the prediction 64(<tau^4>-<tau>^4) - 384 a (5<tau^4> - 4<tau><tau^3>) = -846.85,
    for the exponential and the Papanastasiou-Scriven-Macosko damping functions.
(2) Single mode: eta_[P1] - eta_P1 = 384 a eta0 (tau eps)^4 at low rates.
(3) Single mode, PSM damping, a = 0.05: largest overshoot of the composite function, 76% at eps_eff tau = 1.3."""
import json
import numpy as np
from scipy.integrate import quad
def kbkz(Gk, tk, a, hform='psm'):
    h = (lambda I: 1 / (1 + a * (I - 3))) if hform == 'psm' else (lambda I: np.exp(-a * (I - 3)))
    m = lambda s: sum(G / t * np.exp(-s / t) for G, t in zip(Gk, tk))
    up = 60 * max(tk)
    def shear(g):
        s12 = quad(lambda s: m(s) * h(3 + (g * s)**2) * g * s, 0, up, limit=400, epsabs=0, epsrel=1e-13)[0]
        N1 = quad(lambda s: m(s) * h(3 + (g * s)**2) * (g * s)**2, 0, up, limit=400, epsabs=0, epsrel=1e-13)[0]
        return s12, N1
    def planar(e):
        return quad(lambda s: m(s) * h(1 + 2 * np.cosh(2 * e * s)) * 2 * np.sinh(2 * e * s), 0, up, limit=400, epsabs=0, epsrel=1e-13)[0] / e
    return shear, planar
def comp(sh, g):
    s12, N1 = sh(g); D = np.hypot(N1, 2 * s12); e = g * s12 / D; return e, D / e
out = {}
eta = np.array([.5, .5]); tk = np.array([.2, 1.8]); a = 0.2
mom = lambda n: (eta * tk**n).sum()
c4 = 64 * (mom(4) - mom(1)**4) - 384 * a * (5 * mom(4) - 4 * mom(1) * mom(3)); out['predicted_c4'] = c4
print('predicted eps^4 coefficient', c4)
for hf in ('exp', 'psm'):
    sh, pl = kbkz(eta / tk, tk, a, hf); out[hf] = {}
    for g in (0.01, 0.02, 0.04):
        e, P = comp(sh, g); d = pl(e) - P; c = (d - 16 * (mom(2) - mom(1)**2) * e**2) / e**4
        out[hf][g] = c; print(f'{hf}: eps = {e:.5f}, apparent eps^4 coefficient {c:.3f}')
sh, pl = kbkz([1.], [1.], 0.05)
for g in (0.02, 0.04):
    e, P = comp(sh, g); r = (P - pl(e)) / (384 * 0.05 * e**4); out[f'single_mode_ratio_{g}'] = r
    print(f'single mode: (composite - planar)/(384 a eps^4) = {r:.4f} at eps = {e:.4f}')
best = (0, 0)
for g in np.linspace(0.5, 40, 160):
    e, P = comp(sh, g); r = P / pl(e)
    if r > best[0]: best = (r, e)
out['single_mode_max_overshoot'] = best; print(f'single mode a = 0.05: largest composite/planar = {best[0]:.3f} at eps_eff tau = {best[1]:.2f}')
json.dump(out, open('check_kbkz.json', 'w'), indent=1, default=float)
