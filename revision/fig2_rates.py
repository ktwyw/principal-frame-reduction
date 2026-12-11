import sys, json; sys.path.insert(0, sys.argv[1]); import numpy as np
import fig2_protocol as F
from common import lptt, ucm
out = {}
for e0 in (0.6, 1.0, 2.0, 5.0, 20.0):
    T = 6.0 / e0
    sol, stress, rate = F.protocol(lptt(0.1), e0, T, [(1.0, 1.0)])
    rows = [[e0 * t, sol.sol(t)[-1]] for t in np.linspace(T / 300, T, 300)]
    out[str(e0)] = rows
    print(e0, 'gamma at Hencky 3:', round(np.interp(3, *np.array(rows).T), 2), ' at 6:', round(rows[-1][1], 1), ' 2sinh(6)=', round(2*np.sinh(6), 1))
json.dump(out, open(sys.argv[2], 'w'))
