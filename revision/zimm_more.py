"""Sec. VIII: the Zimm spectrum used for the same PIB solution by King, Pashkovski, Patterson & McKinley
(arXiv:2611.10780), fitted by More, Patterson, Pashkovski & McKinley (J. Fluid Mech. 985, A37, 2024):
tau_p = tau_Z p^(-3 nu), equal moduli, tau_Z = 4.99 s, nu = 0.593.

Computes, for that spectrum, the viscosity-weighted mean relaxation time, the breadth <tau>^2/<tau^2>, the leading
correction 16 eta0 Var(tau) eps^2 as a fraction of 4 eta0 at eps = 0.1 1/s and the coil-stretch rate 1/2 tau_1; then
fits its modulus G_c (tau_Z and nu held fixed, solvent 18 mPa s added to G'') to the figshare moduli of King (2026)
and reports the rms logarithmic misfit, to compare with the spectra of Fig. 7(a). Also evaluates the closed form that
More et al. actually fitted (Rubinstein & Colby; Eq. 33 of King et al.), G* with G_c = 0.96 Pa, chi = 1 - 1/(3 nu),
plus the solvent, against the same figshare moduli, and its zero-shear viscosity G_c tau_Z + eta_s.

Run:  python3 zimm_more.py ../figure_code/data/fig7.json zimm_more.json
"""
import json
import sys

import numpy as np
from scipy.optimize import minimize_scalar

TAU_Z, NU, ETA_S, NMODES = 4.99, 0.593, 0.018, 20000
src, out_path = sys.argv[1], sys.argv[2]
d = json.load(open(src))
w, Gp, Gpp = (np.array(d['data'][k]) for k in ('w', 'Gp', 'Gpp'))
eta_steady = dict(zip(np.round(d['data']['gd'], 4), d['data']['eta']))

tp = TAU_Z * np.arange(1, NMODES + 1, dtype=float) ** (-3 * NU)
m1, m2 = (tp**2).sum() / tp.sum(), (tp**3).sum() / tp.sum()        # <tau>, <tau^2> with weights eta_p = G_c tau_p
breadth, var = m1**2 / m2, m2 - m1**2
corr_at_01 = 16 * var * 0.1**2 / 4                                 # 16 eta0 Var eps^2 / (4 eta0) at eps = 0.1 1/s


def moduli(Gc):
    x = np.outer(w, tp)
    return Gc * (x**2 / (1 + x**2)).sum(1), Gc * (x / (1 + x**2)).sum(1) + ETA_S * w


def misfit(lnGc):
    a, b = moduli(np.exp(lnGc))
    r = np.concatenate([np.log(a / Gp), np.log(b / Gpp)])
    return np.sqrt(np.mean(r**2))


GC_MORE = 0.96
chi = 1 - 1 / (3 * NU); x = w * TAU_Z; den = (1 + x**2) ** (chi / 2)
Gp_rc, Gpp_rc = GC_MORE * x * np.sin(chi * np.arctan(x)) / den, GC_MORE * x * np.cos(chi * np.arctan(x)) / den + ETA_S * w
rms_rc = float(np.sqrt(np.mean(np.concatenate([np.log(Gp_rc / Gp), np.log(Gpp_rc / Gpp)])**2)))
fit = minimize_scalar(misfit, bounds=(-5, 5), method='bounded')
Gc = float(np.exp(fit.x))
out = dict(tau_Z=TAU_Z, nu=NU, n_modes=NMODES, mean_tau=m1, breadth=breadth, var_tau=var,
           leading_correction_fraction_at_0p1=corr_at_01, half_inverse_tau1=1 / (2 * TAU_Z),
           half_inverse_mean_tau=1 / (2 * m1), rms_log_misfit_more_closed_form=rms_rc, eta0_more_closed_form=GC_MORE * TAU_Z + ETA_S,
           Gp_ratio_lowest_frequency=float(Gp_rc[0] / Gp[0]), Gc_fit=Gc, eta0_fit=Gc * tp.sum() + ETA_S, rms_log_misfit_discrete_refit=float(fit.fun),
           eta_steady_at_0p1=float(eta_steady[min(eta_steady, key=lambda g: abs(g - 0.1))]))
json.dump(out, open(out_path, 'w'), indent=1)
for k, v in out.items():
    print(f'{k:40s} {v:.6g}' if isinstance(v, float) else f'{k:40s} {v}')
