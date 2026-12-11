"""Uncertainties of the FENE Brownian-dynamics results that account for the correlation of successive blocks.
(1) Blocking analysis (Flyvbjerg & Petersen 1989) of the 0.5-lambda_H block series of each run.
(2) Scatter of independent replicas (different seeds), including the originally published run.
(3) Time-step checks.
Usage: python3 bd_uncertainty.py bd_replicas.json ../figure_code/data/fene_bd_records.json out.json"""
import json, sys
import numpy as np
runs = json.load(open(sys.argv[1])); pub = json.load(open(sys.argv[2]))
def blocking(x):
    """Flyvbjerg-Petersen: standard error of the mean of a correlated series; returns (naive, plateau estimate)."""
    x = np.asarray(x, float); est = []
    while len(x) >= 7:
        n = len(x); est.append(np.sqrt(x.var(ddof=1) / n))
        x = 0.5 * (x[0:2 * (n // 2):2] + x[1:2 * (n // 2):2])
    return est[0], max(est)
def analyse(r):
    sa, xa = np.array(r['shear_blocks']), np.array(r['ext_blocks']); g, e = r['g'], r['eps']
    S, N1 = sa[:, 0], sa[:, 1] - sa[:, 2]; D = np.hypot(N1, 2 * S); P1c = D / (g * S / D)          # per-block composite
    P1 = (xa[:, 1] - xa[:, 2]) / e
    n1, b1 = blocking(P1c); n2, b2 = blocking(P1)
    ratio = r['ratio']
    return dict(P1c=P1c.mean(), P1=P1.mean(), ratio=ratio, se_naive=ratio * np.hypot(n1 / P1c.mean(), n2 / P1.mean()),
                se_block=ratio * np.hypot(b1 / P1c.mean(), b2 / P1.mean()), inflate=max(b1 / n1, b2 / n2))
pubratio = {}
for p in pub:
    if p.get('tag') == 'curve' and p['b'] == 50.0: pubratio[p['shear']['g']] = p['ratio1']
full = {}
for r in runs:
    if r['tag'] == 'rep': full.setdefault(r['seed'], set()).add(r['g'])
allg = set().union(*full.values()); complete = {sd for sd, gs in full.items() if gs == allg}
runs = [r for r in runs if r['tag'] != 'rep' or r['seed'] in complete]          # only seeds for which every Wi has finished
print('complete replica seeds:', sorted(complete))
out = {}; print(' Wi   published  replicas (ratio)                      mean    SE(repl)  SE(block, one run)  naive  dt/2')
for g in sorted({r['g'] for r in runs}):
    reps = [r for r in runs if r['g'] == g and r['tag'] == 'rep']; dts = [r for r in runs if r['g'] == g and r['tag'] == 'dt']
    if not reps: continue
    an = [analyse(r) for r in reps]
    vals = [a['ratio'] for a in an] + ([pubratio[g]] if g in pubratio else [])
    m = float(np.mean(vals)); se = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else float('nan')
    sb = float(np.mean([a['se_block'] for a in an])); sn = float(np.mean([a['se_naive'] for a in an]))
    out[g] = dict(published=pubratio.get(g), replicas=[a['ratio'] for a in an], n=len(vals), mean=m, se_replicas=se, se_block=sb, se_naive=sn,
                  inflate=float(np.mean([a['inflate'] for a in an])), dt_half=[r['ratio'] for r in dts])
    print(f'{g:5.1f}  {pubratio.get(g, float("nan")):.4f}   ' + ' '.join(f'{v:.4f}' for v in out[g]['replicas']).ljust(36) +
          f'  {m:.4f}  {se:.4f}    {sb:.4f}             {sn:.4f}  ' + ' '.join(f'{v:.4f}' for v in out[g]['dt_half']))
json.dump(out, open(sys.argv[3], 'w'), indent=1)
