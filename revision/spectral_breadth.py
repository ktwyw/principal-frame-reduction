"""Viscosity-weighted moments of standard relaxation spectra (Table IV of the revised manuscript).
<tau^n> = sum G_p tau_p^(n+1) / sum G_p tau_p ; breadth r = <tau>^2/<tau^2>; Var(tau)/<tau>^2 = 1/r - 1."""
import json
import numpy as np
from scipy.special import zeta
from fractions import Fraction
odd = lambda s: (1 - 2.0**-s) * zeta(s)                 # sum over odd p of p^-s
res = {}
# Doi-Edwards: G_p ~ p^-2, tau_p = tau_d p^-2, p odd
m1 = odd(6) / odd(4); m2 = odd(8) / odd(4)
res['Doi-Edwards'] = dict(mean_over_tau1=m1, r=m1**2 / m2, var=m2 / m1**2 - 1)
assert abs(m1 - np.pi**2 / 10) < 1e-14 and abs(m1**2 / m2 - 84 / 85) < 1e-14
# Rouse: equal G_p, tau_p = tau_1 p^-2
m1 = zeta(4) / zeta(2); m2 = zeta(6) / zeta(2)
res['Rouse'] = dict(mean_over_tau1=m1, r=m1**2 / m2, var=m2 / m1**2 - 1)
assert abs(m1**2 / m2 - 0.7) < 1e-14
# Zimm: equal G_p, tau_p = tau_1 p^-3/2
m1 = zeta(3) / zeta(1.5); m2 = zeta(4.5) / zeta(1.5)
res['Zimm'] = dict(mean_over_tau1=m1, r=m1**2 / m2, var=m2 / m1**2 - 1)
# polydisperse Doi-Edwards, log-normal MWD, tau_d ~ M^alpha, simple mixing: r = (84/85) (Mw/Mn)^(-alpha^2)
for pdi in (1.02, 1.05, 1.1, 1.2):
    r = 84 / 85 * pdi ** (-3.4**2)
    res[f'DE log-normal PDI={pdi}'] = dict(r=r, var=1 / r - 1)
# independent check of the polydisperse formula by quadrature over the log-normal distribution of ln M
# (Monte Carlo converges poorly here because tau^3 ~ M^10.2 is heavy-tailed)
pdi = 1.1; sg = np.sqrt(np.log(pdi)); x = np.linspace(-14 * sg, 14 * sg, 400001); wq = np.exp(-x**2 / (2 * sg**2))
p = np.arange(1, 20001, 2.0); Sp = lambda k: (p**-k).sum()
mom = lambda k: np.trapezoid(wq * np.exp(3.4 * k * x), x)      # E[tau_d^k] up to a common factor
S1, S2, S3 = mom(1) * Sp(4), mom(2) * Sp(6), mom(3) * Sp(8)
res['quadrature check PDI=1.1'] = dict(r_quad=(S2 / S1)**2 / (S3 / S1), r_formula=84 / 85 * pdi**-11.56)
for k, v in res.items():
    print(f'{k:28s}', ', '.join(f'{a}={b:.4f}' for a, b in v.items()))
json.dump(res, open('spectral_breadth.json', 'w'), indent=1)
