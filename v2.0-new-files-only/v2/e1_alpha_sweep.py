# Experiment 1 follow-up: LAC at alpha 0.10/0.05/0.02 with bootstrap CIs for the cross-minus-within gap.
# Usage: python v2/e1_alpha_sweep.py <folder with derma224p_* and blood224p_* model files>
import sys, glob, re, os, numpy as np, pandas as pd
O = sys.argv[1]
def quant(s, a):
    n = len(s); return np.sort(s)[min(int(np.ceil((n + 1) * (1 - a))) - 1, n - 1)]
def lac(pc, yc, pt, a): return (1 - pt) <= quant(1 - pc[np.arange(len(yc)), yc], a)
def load(name):
    pat = re.compile(rf'^{name}_f1_s(\d+)_h([01])_m(\d+)\.npz$'); F = {}
    for p in glob.glob(f'{O}/{name}_f1_s*.npz'):
        m = pat.match(os.path.basename(p))
        if m: F.setdefault(int(m[1]), {0: {}, 1: {}})[int(m[2])][int(m[3])] = p
    yt = np.load(f'{O}/{name}_labels.npz')['y_test']
    return {s: {h: np.stack([np.load(hm[h][m])['p_test'] for m in range(4)]) for h in (0, 1)} for s, hm in F.items()}, yt
rows = []
for name in ('derma224p', 'blood224p'):
    P, yt = load(name); N = len(yt)
    for a in (0.10, 0.05, 0.02):
        acc = {k: [] for k in ('c1', 'c4', 'c2', 'w2', 'cov', 'size', 'empty')}; gaps = {}
        for s, PT in P.items():
            for r in range(5):
                perm = np.random.default_rng(r).permutation(N); ci, ei = perm[:N // 2], perm[N // 2:]
                S = lambda h, g, K: lac(PT[h][g:g+K, ci].mean(0), yt[ci], PT[h][g:g+K, ei].mean(0), a)
                acc['c1'].append(np.mean([np.any(S(0, i, 1) != S(1, j, 1), 1).mean() for i in range(4) for j in range(4)]))
                A, B = S(0, 0, 4), S(1, 0, 4); acc['c4'].append(np.any(A != B, 1).mean())
                S2 = {h: [S(h, 0, 2), S(h, 2, 2)] for h in (0, 1)}
                c2 = np.mean([np.any(x != z, 1) for x in S2[0] for z in S2[1]], 0)
                w2 = np.mean([np.any(S2[h][0] != S2[h][1], 1) for h in (0, 1)], 0)
                acc['c2'].append(c2.mean()); acc['w2'].append(w2.mean())
                if r == 0: gaps[s] = (c2, w2)
                ye = yt[ei]; acc['cov'].append((A[np.arange(len(ye)), ye].mean() + B[np.arange(len(ye)), ye].mean()) / 2)
                acc['size'].append((A.sum(1).mean() + B.sum(1).mean()) / 2); acc['empty'].append(((A.sum(1) == 0).mean() + (B.sum(1) == 0).mean()) / 2)
        rng = np.random.default_rng(123); bg = []
        for _ in range(2000):
            cs, ws = [], []
            for s in rng.choice(list(gaps), len(gaps)):
                c, w = gaps[s]; i = rng.integers(0, len(c), len(c)); cs.append(c[i].mean()); ws.append(w[i].mean())
            bg.append(np.mean(cs) - np.mean(ws))
        m = {k: np.mean(v) for k, v in acc.items()}
        rows.append(dict(dataset=name, alpha=a, cov=m['cov'], size=m['size'], empty=m['empty'], cross_K1=m['c1'], cross_K4=m['c4'],
                         cross_K2=m['c2'], within_K2=m['w2'], gap=m['c2'] - m['w2'], gap_lo=np.percentile(bg, 2.5), gap_hi=np.percentile(bg, 97.5)))
print(pd.DataFrame(rows).round(3).to_string(index=False))
