# Usage: python v2/e3_analyze.py <folder holding e3_update/>
import sys
O = sys.argv[1]
import numpy as np, pandas as pd, os
R = O + '/e3_update'
def quant(s, a=0.1):
    n = len(s); return np.sort(s)[min(int(np.ceil((n + 1) * (1 - a))) - 1, n - 1)]
def lac(pc, yc, pt): return (1 - pt) <= quant(1 - pc[np.arange(len(yc)), yc])
yt = np.load(f'{R}/labels.npz')['y_test']; N = len(yt)
ld = lambda s, tag, m: np.load(f'{R}/e3_s{s}_{tag}_m{m}.npz')['p_test']
splits = [s for s in range(3) if all(os.path.exists(f'{R}/e3_s{s}_{t}_m{m}.npz') for t, M in [('old', 8), ('d25', 4), ('d50', 4), ('d100', 4)] for m in range(M))]
print('complete splits:', splits)
rows, ind = [], {}
for s in splits:
    old = np.stack([ld(s, 'old', m) for m in range(8)])
    comps = {'seed only (old vs old)': (old[:4], old[4:])}
    for d in (25, 50, 100): comps[f'update +{d}% new lesions'] = (old[:4], np.stack([ld(s, f'd{d}', m) for m in range(4)]))
    for r in range(5):
        perm = np.random.default_rng(r).permutation(N); ci, ei = perm[:N // 2], perm[N // 2:]
        for name, (A, B) in comps.items():
            k1 = np.mean([np.any(lac(A[i][ci], yt[ci], A[i][ei]) != lac(B[j][ci], yt[ci], B[j][ei]), 1).mean() for i in range(4) for j in range(4)])
            SA, SB = lac(A.mean(0)[ci], yt[ci], A.mean(0)[ei]), lac(B.mean(0)[ci], yt[ci], B.mean(0)[ei])
            d4 = np.any(SA != SB, 1)
            if r == 0: ind[(name, s)] = d4.astype(float)
            ye = yt[ei]
            rows.append(dict(comparison=name, split=s, K1=k1, K4=d4.mean(),
                             cov_B=SB[np.arange(len(ye)), ye].mean(), acc_B=np.mean([(B[j].argmax(1) == yt).mean() for j in range(4)])))
df = pd.DataFrame(rows).groupby('comparison', sort=False).agg(K1=('K1', 'mean'), K4=('K4', 'mean'), K4_sd_splits=('K4', 'std'),
                                                              cov=('cov_B', 'mean'), acc=('acc_B', 'mean')).reset_index()
pd.set_option('display.width', 200); print(df.round(3).to_string(index=False))
rng = np.random.default_rng(1)
for d in (25, 50, 100):
    name = f'update +{d}% new lesions'; ex = []
    for _ in range(3000):
        i = rng.integers(0, N - N // 2, N - N // 2); ss = rng.choice(splits, len(splits))
        ex.append(np.mean([ind[(name, s)][i].mean() - ind[('seed only (old vs old)', s)][i].mean() for s in ss]))
    obs = np.mean([ind[(name, s)].mean() - ind[('seed only (old vs old)', s)].mean() for s in splits])
    print(f'{name}: excess over seed-only at K=4 = {obs:.3f}  95% CI [{np.percentile(ex, 2.5):.3f}, {np.percentile(ex, 97.5):.3f}]')
