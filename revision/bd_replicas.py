"""Independent replicas (different seeds) of the FENE BD shear -> composite -> planar-extension pipeline,
with fine blocks (0.5 lambda_H) kept for a blocking (Flyvbjerg-Petersen) analysis, plus time-step checks
near the coil-stretch transition and at the highest rate.

Usage:  python3 bd_replicas.py ../figure_code OUT.json [as-published | all]
  as-published (default): the runs used in the paper (seeds 101, 202, 303 at every Wi; halved time step, seed 501,
                          at Wi = 1, 2, 100); 33 cases, as in bd_replicas.json.
  all:                    also seed 404 and a second halved-time-step run (seed 502) at Wi = 1, 2. These runs were
                          started for the paper but did not finish in time; including them changes Table V slightly.
Each case is seeded, so results do not depend on the number of processes (environment variable BD_PROCS, default:
all cores). Runtime: several hours on 2 cores; roughly proportional to 1/(number of cores) up to about 30 cores."""
import sys, json, os
sys.path.insert(0, sys.argv[1])          # repository figure_code directory
import numpy as np
import fene_bd as F
from multiprocessing import Pool

def shear_blocks(g, b, dt, seed):
    a = F.run([[0, g, 0], [0, 0, 0], [0, 0, 0]], b, dt=dt, seed=seed, nblk=60)
    return a.tolist()

def ext_blocks(e, b, dt, seed):
    a = F.run(np.diag([e, -e, 0.0]), b, dt=dt, teq=40.0, seed=seed, nblk=60)
    return a.tolist()

def case(args):
    tag, b, g, dts, seed = args
    dt = (0.004 if g <= 10 else (0.002 if g <= 30 else 0.001)) * dts
    sa = np.array(shear_blocks(g, b, dt, seed))
    S, N1 = sa[:, 0].mean(), (sa[:, 1] - sa[:, 2]).mean()
    D = np.hypot(N1, 2 * S); e = g * S / D; P1c = D / e
    edt = (0.004 if e < 3 else 0.002) * dts
    xa = np.array(ext_blocks(e, b, edt, seed + 1000))
    P1 = ((xa[:, 1] - xa[:, 2]) / e).mean()
    print(f'[{tag}] Wi={g} dts={dts} seed={seed}: eps={e:.4f} comp={P1c:.4f} planar={P1:.4f} ratio={P1c/P1:.4f}', flush=True)
    return dict(tag=tag, b=b, g=g, dts=dts, seed=seed, dt=dt, edt=edt, eps=e, P1c=P1c, P1=P1, ratio=P1c / P1,
                shear_blocks=sa.tolist(), ext_blocks=xa.tolist())

WI = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0)
CASES = ([('dt', 50.0, g, 0.5, 501) for g in (100.0, 1.0, 2.0)] +
         [('rep', 50.0, g, 1.0, s) for s in (101, 202, 303, 404) for g in sorted(WI, reverse=True)] +
         [('dt', 50.0, g, 0.5, 502) for g in (1.0, 2.0)])

if __name__ == '__main__':
    out = sys.argv[2]
    mode = sys.argv[3] if len(sys.argv) > 3 else 'as-published'
    if mode == 'as-published':
        CASES = [c for c in CASES if c[4] in (101, 202, 303, 501)]
    elif mode != 'all':
        sys.exit('mode must be as-published or all')
    res = []
    with Pool(int(os.environ.get('BD_PROCS', os.cpu_count()))) as p:
        for r in p.imap_unordered(case, CASES):
            res.append(r); json.dump(res, open(out, 'w'))
