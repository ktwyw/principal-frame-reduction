"""Independent check of Sec. V D: two linear-PTT modes with unequal eps (the pair of Fig. 4, unrounded parameters as in
figure_code/fig4_outside.py) give a composite function up to 59% above the planar viscosity; with the rounded parameters
quoted in the caption of Fig. 4 the overshoot is 60%. Also the high-rate factor 0.890 for the common-eps pair."""
import json
import numpy as np
from scipy.optimize import brentq
def shear(g, tau, eps):            # one linear-PTT mode (xi = 0), stresses in units of its viscosity
    f = brentq(lambda f: f - 1 - eps * 2 * (g * tau)**2 / f**2, 1, 1e12)
    return g / f, 2 * g * g * tau / f**2
def planar(e, tau, eps):
    def F(f): return f - 1 - eps * (f / (f - 2 * e * tau) + f / (f + 2 * e * tau) - 2)
    f = brentq(F, max(1, 2 * e * tau) + 1e-12, 1e12)
    return (f / (f - 2 * e * tau) - f / (f + 2 * e * tau)) / (tau * e)
def overshoot(modes):
    best = (0, 0)
    for g in np.logspace(-2, 5, 3000):
        s12 = sum(p * shear(g, t, ep)[0] for p, t, ep in modes); N1 = sum(p * shear(g, t, ep)[1] for p, t, ep in modes)
        D = np.hypot(N1, 2 * s12); e = g * s12 / D
        r = (D / e) / sum(p * planar(e, t, ep) for p, t, ep in modes)
        if r > best[0]: best = (r, e)
    return best
unrounded = [(0.4692560315550124, 2.422716318685524, 0.08047825511831319), (0.5307439684449876, 0.11263365816017955, 0.001533190976120176)]
tb = sum(p * t for p, t, _ in unrounded)
rounded = [(0.47, 2.02 * tb, 0.080), (0.53, 0.094 * tb, 0.0015)]
out = dict(unrounded=overshoot(unrounded), rounded=overshoot(rounded),
           plateau_factor=(.5 * .2**(-1 / 3) + .5 * 1.8**(-1 / 3))**2 / (.5 * .2**(-2 / 3) + .5 * 1.8**(-2 / 3)))
print('largest composite/planar, unrounded parameters:', out['unrounded'][0], '; rounded:', out['rounded'][0], '; plateau factor', out['plateau_factor'])
json.dump(out, open('check_ptt_unequal_eps.json', 'w'), indent=1)
