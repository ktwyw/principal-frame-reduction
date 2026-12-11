"""Sufficiency part of Proposition 2: a model of the structural form (16) that is NOT of the form of Eq. (9),
Giesekus plus the off-diagonal double-commutator terms -kappa [A,[A,D]] and kappa2 tr(D^2) [A,[A,D^2]], must follow
start-up of planar extension exactly under the rate-controlled protocol (tested at rates where the modified model
can sustain the protocol; at higher rates its shear stress changes sign). Units eta0 = tau = 1."""
import numpy as np, json
from scipy.integrate import solve_ivp
al, k1, k2 = 0.2, 0.2, 0.1
com = lambda A, B: A @ B - B @ A
def F(s, L, on=True):
    D, W = (L + L.T) / 2, (L - L.T) / 2
    out = W @ s - s @ W + D @ s + s @ D + 2 * D - (s + al * s @ s)
    if on: out = out - k1 * com(s, com(s, D)) + k2 * np.trace(D @ D) * com(s, com(s, D @ D))
    return out
IU = np.triu_indices(3)
def sym(v): M = np.zeros((3, 3)); M[IU] = v; return M + M.T - np.diag(np.diag(M))
def protocol(e0, T, on):
    def rate(v):
        s = sym(v); S, N1 = s[0, 1], s[0, 0] - s[1, 1]
        return 2 * e0 if abs(S) < 1e-14 else e0 * np.hypot(N1, 2 * S) / S
    return solve_ivp(lambda t, v: F(sym(v), np.array([[0, rate(v), 0], [0, 0, 0], [0, 0, 0.]]), on)[IU], [0, T], np.zeros(6), method='Radau', rtol=1e-10, atol=1e-13, dense_output=True)
planar = lambda e0, T: solve_ivp(lambda t, v: F(sym(v), np.diag([e0, -e0, 0.]), True)[IU], [0, T], np.zeros(6), method='Radau', rtol=1e-10, atol=1e-13, dense_output=True)
out = {}
for e0, T in ((0.2, 60.0), (0.4, 60.0)):                    # run to the steady state
    p, p0, x = protocol(e0, T, True), protocol(e0, T, False), planar(e0, T)
    ts = np.linspace(T / 600, T, 600)
    r = np.array([np.diff(np.linalg.eigvalsh(sym(p.sol(t))[:2, :2]))[0] / (sym(x.sol(t))[0, 0] - sym(x.sol(t))[1, 1]) for t in ts])
    # shear histories differ between the modified and the unmodified model (the off-diagonal terms change the orientation):
    rel = lambda t: abs(sym(p.sol(t))[0, 1] - sym(p0.sol(t))[0, 1]) / abs(sym(p0.sol(t))[0, 1])
    dS = max(rel(t) for t in ts[5:]); dS8 = max(rel(t) for t in ts[5:] if t <= 8.0)
    out[e0] = dict(max_dev=float(np.max(abs(r - 1))), shear_stress_change=float(dS), shear_stress_change_first_8tau=float(dS8),
                   steady_shear_stress_change=float(rel(T)))
    print(f'e0 tau = {e0}: max |shear/planar - 1| = {np.max(abs(r-1)):.1e}; the added terms change the shear stress by up to '
          f'{100*dS:.1f}% (steady state {100*rel(T):.1f}%; first 8 tau {100*dS8:.1f}%)')
# The protocol requires sigma_12 > 0. Highest rate at which the modified model can follow it (bisection on e0):
def sustained(e0, T=60.0):
    ev = lambda t, v: sym(v)[0, 1] - 1e-9 if t > 0.01 else 1.0
    ev.terminal = True
    def rate(v):
        s = sym(v); S, N1 = s[0, 1], s[0, 0] - s[1, 1]
        return 2 * e0 if abs(S) < 1e-14 else e0 * np.hypot(N1, 2 * S) / S
    sol = solve_ivp(lambda t, v: F(sym(v), np.array([[0, rate(v), 0], [0, 0, 0], [0, 0, 0.]]), True)[IU], [0, T], np.zeros(6),
                    method='Radau', rtol=1e-10, atol=1e-13, events=ev)
    return sol.t[-1] >= T - 1e-9
assert sustained(0.4) and not sustained(0.45)
lo, hi = 0.4, 0.45
for _ in range(12):
    m = 0.5 * (lo + hi); lo, hi = (m, hi) if sustained(m) else (lo, m)
out['highest_sustained_rate'] = lo
print(f'the modified model follows the protocol up to e0 tau = {lo:.3f}; at 0.45 its shear stress reaches zero')
json.dump(out, open('structural_form_check.json', 'w'), indent=1)
