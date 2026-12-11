"""Spectral breadth of polydisperse reptation, log-normal weight distribution of ln M, tau_d ~ M^3.4.
Single-chain Doi-Edwards tube survival F(t) = (8/pi^2) sum_odd p^-2 exp(-p^2 t / tau_d).
  linear mixing:                 G(t) = G_N sum_i w_i F_i(t)                       (simple reptation)
  double reptation (des Cloizeaux 1988, as published): G(t) = G_N [sum_i w_i F_i(t)]^2
  double reptation, 'renormalized' variant often used since (monodisperse limit equal to Doi-Edwards):
                                 G(t) = G_N [sum_i w_i F_i(t)^(1/2)]^2."""
import json
import numpy as np
p = np.arange(1, 400, 2.0)
F = lambda x: (8 / np.pi**2) * (np.exp(-np.outer(x, p**2)) / p**2).sum(1)      # x = t / tau_d
def breadth(pdi, rule, nq=80):
    sg = np.sqrt(np.log(pdi)); z, wz = np.polynomial.hermite_e.hermegauss(nq); w = wz / wz.sum()
    tauM = np.exp(3.4 * sg * z)                                   # tau_d of each component (median = 1)
    t = np.logspace(np.log10(tauM.min()) - 5, np.log10(tauM.max()) + 2.5, 30000)
    Fi = np.array([F(t / tm) for tm in tauM])
    G = {'linear': lambda: w @ Fi, 'double': lambda: (w @ Fi)**2,
         'double_sqrt': lambda: (w @ np.sqrt(np.clip(Fi, 0, None)))**2}[rule]()
    m = [np.trapezoid(t**n * G, t) / [1, 1, 2][n] for n in range(3)]
    return (m[1] / m[0])**2 / (m[2] / m[0])
out = {}
for pdi in (1.0001, 1.02, 1.05, 1.1, 1.2):
    a, b, c = breadth(pdi, 'linear'), breadth(pdi, 'double'), breadth(pdi, 'double_sqrt')
    out[pdi] = dict(linear=a, double=b, double_sqrt=c, formula=84 / 85 * pdi**-11.56)
    print(f'Mw/Mn = {pdi}: linear mixing {a:.3f} (formula {84/85*pdi**-11.56:.3f}); double reptation {b:.3f}; sqrt variant {c:.3f}')
# monodisperse double reptation exactly: G ~ F^2 = sum_{p,q odd} (8/pi^2)^2 p^-2 q^-2 exp(-(p^2+q^2) t/tau_d)
pp = np.arange(1, 801, 2.0); W = np.outer(1 / pp**2, 1 / pp**2); T = 1 / (pp[:, None]**2 + pp[None, :]**2)
M = [(W * T**(n + 1)).sum() for n in range(3)]
out['monodisperse_exact'] = (M[1] / M[0])**2 / (M[2] / M[0])
print(f"monodisperse double reptation, exact double sum: {out['monodisperse_exact']:.5f}")
json.dump(out, open('double_reptation.json', 'w'), indent=1)
