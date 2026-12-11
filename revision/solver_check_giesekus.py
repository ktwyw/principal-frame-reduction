"""Full-tensor steady shear solver vs the closed-form Giesekus (1982) solution (no solvent; eta0 = tau = 1):
chi^2 = ([1 + 16 a (1-a) Wi^2]^(1/2) - 1) / (8 a (1-a) Wi^2),  L = (1 - chi)/(1 + (1 - 2a) chi),
eta = (1 - L)^2 / (1 + (1 - 2a) L),  Psi1 = 2 L (1 - a L) / (a (1 - L) Wi^2),  Psi2 = -L / Wi^2."""
import sys, json; sys.path.insert(0, sys.argv[1]); import numpy as np
from lib import giesekus, steady, Lshear
a = 0.2; m = giesekus(a); worst = 0; rows = []
for g in [0.03, 0.1, 0.3, 1, 3, 10, 30, 100]:
    s = m['stress'](steady(m, Lshear(g)))
    k = 8 * a * (1 - a) * g * g; sq = np.sqrt(1 + 2 * k); chi = np.sqrt(2 / (sq + 1))     # cancellation-free forms
    omc = 2 * k / (sq + 1)**2 / (1 + chi)                                                    # 1 - chi
    L = omc / (1 + (1 - 2 * a) * chi)
    eta = (1 - L)**2 / (1 + (1 - 2 * a) * L); Psi1 = 2 * L * (1 - a * L) / (a * (1 - L) * g * g); Psi2 = -L / g**2
    num = np.array([s[0, 1] / g, (s[0, 0] - s[1, 1]) / g**2, (s[1, 1] - s[2, 2]) / g**2])
    ana = np.array([eta, Psi1, Psi2]); err = np.max(abs(num / ana - 1)); worst = max(worst, err)
    rows.append([g, *num, *ana, err]); print(f'Wi={g:6.2f}: eta {num[0]:.10f} vs {ana[0]:.10f}; Psi1 {num[1]:.8e} vs {ana[1]:.8e}; Psi2 {num[2]:.8e} vs {ana[2]:.8e}; max rel err {err:.1e}')
print('worst', worst); json.dump(dict(rows=rows, worst=worst), open(sys.argv[2], 'w'))
