"""Accuracy of the full-tensor steady solver against closed-form UCM solutions (units eta0 = tau = 1).
Shear: s12 = g, N1 = 2 g^2, N2 = 0.  Planar extension: s11 - s22 = 4e/(1-4e^2), s33 - s22 = 2e/(1+2e)."""
import sys, json; sys.path.insert(0, sys.argv[1]); import numpy as np
from lib import ucm, steady, Lshear, Lext, composite
m = ucm(); rows = []; worst = dict(shear=0, planar=0, composite=0)
for g in [0.03, 0.1, 0.3, 1, 3, 10, 30, 100]:
    s = m['stress'](steady(m, Lshear(g), T=2000)); S, N1, N2 = s[0, 1], s[0, 0] - s[1, 1], s[1, 1] - s[2, 2]
    es = max(abs(S / g - 1), abs(N1 / (2 * g * g) - 1), abs(N2) / (2 * g * g))
    e, P1, P2 = composite(s, g)
    x = m['stress'](steady(m, Lext(e), T=40000))
    ex = max(abs((x[0, 0] - x[1, 1]) / e / (4 / (1 - 4 * e * e)) - 1), abs((x[2, 2] - x[1, 1]) / e / (2 / (1 + 2 * e)) - 1))
    ec = max(abs(P1 / (4 / (1 - 4 * e * e)) - 1), abs(P2 / (2 / (1 + 2 * e)) - 1))
    worst = dict(shear=max(worst['shear'], es), planar=max(worst['planar'], ex), composite=max(worst['composite'], ec))
    rows.append([g, e, es, ex, ec]); print(f'g={g:7.2f} eps_eff={e:.6f}  shear err {es:.1e}  planar err {ex:.1e}  composite vs closed form {ec:.1e}')
print('worst', worst); json.dump(dict(rows=rows, worst=worst), open(sys.argv[2], 'w'), indent=1)
