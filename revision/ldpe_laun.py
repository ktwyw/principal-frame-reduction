"""Sensitivity of the King-McKinley composite function for the LDPE CA820 melt of Zatloukal (2016, 170 C)
to the exponent l of the modified Laun rule, N1 = 2 G'(w) [1 + (G'/G'')^2]^l at gdot = w (King & McKinley, Eq. A1).
Inputs from Zatloukal (2016): 12-mode Maxwell spectrum (Table 6) and Carreau-Yasuda shear viscosity (Table 2:
eta0 = 4376.6 Pa s, lambda = 0.2151 s, a = 0.4919, n = 0.3464).
Also: viscosity-weighted spectral breadth <tau>^2/<tau^2> of the same spectrum (Eq. 34 of the manuscript)."""
import json
import numpy as np
lam = np.array([0.00070958, 0.00221, 0.00687, 0.02137, 0.06647, 0.2068, 0.64336, 2.00152, 6.22686, 19.3721, 60.2679, 187.497])
G = np.array([83406.2, 40900.0, 14940.9, 12444.4, 5911.72, 2964.37, 1233.07, 458.126, 95.8614, 14.7097, 4.097244707, 0.07147408])
eta0_spec = (G * lam).sum()
m1 = (G * lam**2).sum() / eta0_spec; m2 = (G * lam**3).sum() / eta0_spec
out = dict(eta0_spectrum=eta0_spec, mean_tau=m1, mean_tau2=m2, breadth=m1**2 / m2, Psi10=2 * eta0_spec * m1)
print(f'eta0 from spectrum {eta0_spec:.1f} Pa s (paper: 4376.6); <tau> = {m1:.3f} s; <tau>^2/<tau^2> = {m1**2/m2:.4f}')
def moduli(w):
    x = np.outer(w, lam); return (G * x**2 / (1 + x**2)).sum(1), (G * x / (1 + x**2)).sum(1)
eta = lambda g: 4376.6 / (1 + (0.2151 * g)**0.4919)**((1 - 0.3464) / 0.4919)
g = np.logspace(-2, 3, 200)
Gp, Gpp = moduli(g)
rows = {}
for l in (0.0, 0.7, 2.23):
    N1 = 2 * Gp * (1 + (Gp / Gpp)**2)**l
    S = eta(g) * g
    D = np.hypot(N1, 2 * S); e = g * S / D; P1 = D / e
    rows[str(l)] = dict(g=g.tolist(), eps=e.tolist(), P1=P1.tolist(), N1=N1.tolist())
r = {}
for gg in (0.1, 1.0, 10.0, 100.0):
    i = np.argmin(abs(g - gg))
    vals = {l: rows[l]['P1'][i] for l in rows}
    r[gg] = vals
    print(f'gdot = {g[i]:7.3f}: G\'/G\'\' = {Gp[i]/Gpp[i]:.2f}; eta_[P1] (l=0, 0.7, 2.23) = ' + ', '.join(f'{v:9.0f}' for v in vals.values())
          + f'  ratio 2.23/0.7 = {vals["2.23"]/vals["0.7"]:.2f};  eps_eff(l=0.7, 2.23) = {rows["0.7"]["eps"][i]:.3f}, {rows["2.23"]["eps"][i]:.3f}')
# ratio at equal effective rate; eps_eff(gdot) has a maximum (at gdot ~ 500 s^-1 for l = 2.23), so interpolate on the
# rising branch only
def branch(l):
    e = np.array(rows[l]['eps']); k = int(np.argmax(e)); assert np.all(np.diff(e[:k + 1]) > 0)
    return e[:k + 1], np.array(rows[l]['P1'])[:k + 1]
at = lambda l, x: np.interp(x, *branch(l))
for ee in (0.1, 1.0, 10.0, 20.0):
    a = at('0.7', ee); b = at('2.23', ee)
    print(f'eps_eff = {ee}: eta_[P1] l=0.7 {a:.0f}, l=2.23 {b:.0f}, ratio {b/a:.2f}')
    out[f'ratio_at_eps_{ee}'] = b / a
xx = np.logspace(0, np.log10(20), 400)          # range of the planar data of Zatloukal (2016) shown by King & McKinley
a7, a2 = at('0.7', xx), at('2.23', xx)
out.update(range_l223=[a2.min(), a2.max()], l07_at1=a7[0], l07_at20=a7[-1], ratio_range=[(a2 / a7).min(), (a2 / a7).max()])
print(f'1 <= eps_eff <= 20: l=2.23 composite {a2.min():.0f}-{a2.max():.0f}; l=0.7 composite {a7[0]:.0f} -> {a7[-1]:.0f}; ratio {(a2/a7).min():.2f} -> {(a2/a7).max():.2f}')
json.dump(dict(summary=out, curves=rows), open('ldpe_laun.json', 'w'))
