"""A model whose steady solution set is that of the Giesekus model in EVERY flow (so the steady reduction
holds exactly), but whose diagonal eigenframe equations depend on D_perp, so the transient protocol fails.
F_mod = F_G + kappa * tr(D_perp^2) * diag_A(F_G),  F_G = D.s + s.D + 2D - (s + alpha s^2)   (corotational form).
Units eta0 = tau = 1."""
import numpy as np, json, sys
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
al, kap = 0.2, float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
def parts(s, D):
    w, V = np.linalg.eigh(s)
    diagA = lambda M: V @ np.diag(np.diag(V.T @ M @ V)) @ V.T
    return diagA, D - diagA(D)
def F(s, L, k):
    D, W = (L + L.T) / 2, (L - L.T) / 2
    FG = D @ s + s @ D + 2 * D - (s + al * s @ s)
    if k:
        diagA, Dp = parts(s, D); FG = FG + k * np.trace(Dp @ Dp) * diagA(FG)
    return W @ s - s @ W + FG
IU = np.triu_indices(3)
def sym(v): M = np.zeros((3, 3)); M[IU] = v; return M + M.T - np.diag(np.diag(M))
def steady(L, k, T=60):
    f = lambda t, v: F(sym(v), L, k)[IU]
    sol = solve_ivp(f, [0, T], np.zeros(6), method='LSODA', rtol=1e-11, atol=1e-13)
    v = fsolve(lambda v: f(0, v), sol.y[:, -1], xtol=1e-14); return sym(v), np.max(abs(f(0, v)))
out = {}
# steady: shear and planar extension, modified vs Giesekus
for g in (0.3, 1.0, 3.0, 10.0):
    sG, rG = steady(np.array([[0, g, 0], [0, 0, 0], [0, 0, 0.]]), 0)
    sM, rM = steady(np.array([[0, g, 0], [0, 0, 0], [0, 0, 0.]]), kap)
    S, N1, N2 = sM[0, 1], sM[0, 0] - sM[1, 1], sM[1, 1] - sM[2, 2]; Dl = np.hypot(N1, 2 * S); e = g * S / Dl
    xM, _ = steady(np.diag([e, -e, 0.]), kap)
    P1 = (xM[0, 0] - xM[1, 1]) / e
    out[f'steady g={g}'] = dict(shear_diff=float(np.max(abs(sM - sG)) / np.max(abs(sG))), comp_vs_planar=float(Dl / e / P1 - 1), resid=float(max(rG, rM)))
    print(f'gdot={g}: |s_mod - s_G|/|s_G| = {out[f"steady g={g}"]["shear_diff"]:.1e}; composite/planar - 1 = {Dl/e/P1-1:.1e}')
# transient: rate-controlled protocol vs start-up of planar extension
def protocol(e0, k, T):
    def rate(v):
        s = sym(v); S, N1 = s[0, 1], s[0, 0] - s[1, 1]
        return 2 * e0 if abs(S) < 1e-14 else e0 * np.hypot(N1, 2 * S) / S
    f = lambda t, v: F(sym(v), np.array([[0, rate(v), 0], [0, 0, 0], [0, 0, 0.]]), k)[IU]
    return solve_ivp(f, [0, T], np.zeros(6), method='LSODA', rtol=1e-10, atol=1e-13, dense_output=True)
def planar(e0, k, T):
    f = lambda t, v: F(sym(v), np.diag([e0, -e0, 0.]), k)[IU]
    return solve_ivp(f, [0, T], np.zeros(6), method='LSODA', rtol=1e-10, atol=1e-13, dense_output=True)
for e0 in (0.4, 1.0):
    T = 8.0 if e0 < 0.5 else 4.0
    for k in (0.0, kap):
        p, x = protocol(e0, k, T), planar(e0, k, T)
        ts = np.linspace(T / 200, T, 200); r = []
        for t in ts:
            s = sym(p.sol(t)); w = np.linalg.eigvalsh(s[:2, :2]); xs = sym(x.sol(t))
            r.append((w[1] - w[0]) / (xs[0, 0] - xs[1, 1]))
        r = np.array(r); i = np.argmax(abs(r - 1))
        out[f'protocol e0={e0} kappa={k}'] = dict(max_dev=float(r[i] - 1), at_hencky=float(e0 * ts[i]), final=float(r[-1]))
        print(f'e0 tau={e0}, kappa={k}: max (shear/planar - 1) = {r[i]-1:+.3e} at Hencky strain {e0*ts[i]:.2f}; final ratio {r[-1]:.4f}')
json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else 'transient_counterexample.json', 'w'), indent=1)
# three-dimensional flows I and II of Table III: steady states of the modified model equal those of the Giesekus model
L3 = {'I': np.array([[-0.15, 2, 0], [0, -0.15, 0], [0, 0, 0.3]]),
      'II': np.array([[0.2, 1.5, 0.7], [0, -0.3, 0.9], [0.4, 0, 0.1]])}
for k, L in L3.items():
    sG, _ = steady(L, 0); sM, rM = steady(L, kap)
    d = float(np.max(abs(sM - sG)) / np.max(abs(sG))); out[f'steady 3D flow {k}'] = d
    print(f'3D flow {k}: |s_mod - s_G|/|s_G| = {d:.1e} (residual {rM:.1e})')
json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else 'transient_counterexample.json', 'w'), indent=1)
