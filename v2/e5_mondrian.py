# Experiment 5: Mondrian (2-group, entropy-defined) calibration vs a single threshold; per-group coverage, set size, update churn.
# Usage: python v2/e5_mondrian.py <folder e3_update>
import sys, numpy as np, pandas as pd
R = sys.argv[1]
def quant(s, a=0.1):
    n = len(s); return np.sort(s)[min(int(np.ceil((n + 1) * (1 - a))) - 1, n - 1)] if n else 1.0
H = lambda p: -(p * np.log(p + 1e-12)).sum(1)
def sets(pc, yc, pt, mondrian, frac=0.2):
    if not mondrian: return (1 - pt) <= quant(1 - pc[np.arange(len(yc)), yc])
    cut = np.quantile(H(pc), 1 - frac); gc, gt = H(pc) > cut, H(pt) > cut
    S = np.zeros_like(pt, dtype=bool)
    for g in (False, True):
        q = quant(1 - pc[gc == g][np.arange((gc == g).sum()), yc[gc == g]]); S[gt == g] = (1 - pt[gt == g]) <= q
    return S
yt = np.load(f'{R}/labels.npz')['y_test']; N = len(yt)
ld = lambda s, tag, m: np.load(f'{R}/e3_s{s}_{tag}_m{m}.npz')['p_test']
rows = []
for s in range(3):
    old = np.stack([ld(s, 'old', m) for m in range(4)]).mean(0); new = np.stack([ld(s, 'd25', m) for m in range(4)]).mean(0)
    for r in range(5):
        perm = np.random.default_rng(r).permutation(N); ci, ei = perm[:N // 2], perm[N // 2:]; ye = yt[ei]
        for mond in (False, True):
            S0, S1 = sets(old[ci], yt[ci], old[ei], mond), sets(new[ci], yt[ci], new[ei], mond)
            gU = H(old[ei]) > np.quantile(H(old[ci]), 0.8); cov = S0[np.arange(len(ye)), ye]
            rows.append(dict(method='Mondrian (2 groups)' if mond else 'single threshold', cov_all=cov.mean(), cov_uncertain=cov[gU].mean(),
                             cov_confident=cov[~gU].mean(), size_uncertain=S0[gU].sum(1).mean(), size_confident=S0[~gU].sum(1).mean(),
                             churn_update25=np.any(S0 != S1, 1).mean()))
print(pd.DataFrame(rows).groupby('method', sort=False).mean().round(3).to_string())
