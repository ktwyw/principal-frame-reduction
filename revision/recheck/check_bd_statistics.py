"""Independent check of the Brownian-dynamics statistics quoted in Sec. VI, Table V and Sec. S7 of the supplementary material, from ../bd_uncertainty.json:
means and standard errors over the 4 runs, relative standard errors (replica and blocking), the inflation factor of the
blocking analysis, the bound 'at most 0.25%' for Wi >= 2, and the deficit at Wi = 1 relative to the Hookean check (about 0.8%).
Also recomputes eps_eff and eta_[P1] of every row of Table V from the tabulated eta and N1."""
import json, os
import numpy as np
U = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'bd_uncertainty.json')))
out = {}
for k, v in U.items():
    out[k] = dict(mean=v['mean'], se=v['se_replicas'], rel_se_pct=100 * v['se_replicas'] / v['mean'], rel_se_block_pct=100 * v['se_block'] / v['mean'])
    print(f"Wi = {k:>5}: {v['mean']:.4f} +- {v['se_replicas']:.4f}  (rel. SE {out[k]['rel_se_pct']:.3f}%, blocking {out[k]['rel_se_block_pct']:.3f}%)")
out['max_rel_se_Wi_ge_2_pct'] = max(out[k]['rel_se_pct'] for k in U if float(k) >= 2)
out['inflation_max'] = max(v['inflate'] for v in U.values())
out['deficit_Wi1_vs_hookean_pct'] = 100 * (1 - U['1.0']['mean'] / (7.98 / 8.04))
print('largest relative SE for Wi >= 2: %.3f%%; blocking inflation up to %.2f; deficit at Wi = 1 relative to Hookean: %.2f%%'
      % (out['max_rel_se_Wi_ge_2_pct'], out['inflation_max'], out['deficit_Wi1_vs_hookean_pct']))
rows = [(0.5, .900, .39), (1, .869, 1.44), (2, .791, 4.63), (3, .718, 8.40), (5, .608, 16.13), (10, .452, 33.91), (20, .318, 63.63),
        (30, .254, 88.72), (50, .188, 131.47), (100, .124, 217.92)]
for Wi, eta, N1 in rows:
    s = eta * Wi; D = np.hypot(N1, 2 * s); print(f'Table V, Wi = {Wi}: eps_eff = {Wi * s / D:.3f}, eta_[P1] = {D * D / (Wi * s):.2f}')
json.dump(out, open('check_bd_statistics.json', 'w'), indent=1)
