# Experiment 4: post-hoc anchoring of a model update: (1-w)*updated + w*old ensemble probabilities, recalibrated (LAC).
# Usage: python v2/e4_anchoring.py <folder e3_update>
import sys, numpy as np, pandas as pd
R = sys.argv[1]
def quant(s, a=0.1):
    n = len(s); return np.sort(s)[min(int(np.ceil((n + 1) * (1 - a))) - 1, n - 1)]
def lac(pc, yc, pt): return (1 - pt) <= quant(1 - pc[np.arange(len(yc)), yc])
yt = np.load(f'{R}/labels.npz')['y_test']; N = len(yt)
ld = lambda s, tag, m: np.load(f'{R}/e3_s{s}_{tag}_m{m}.npz')['p_test']
rows = []
for s in range(3):
    old = np.stack([ld(s, 'old', m) for m in range(4)]).mean(0); old2 = np.stack([ld(s, 'old', m) for m in range(4, 8)]).mean(0)
    for d in (25, 50, 100):
        new = np.stack([ld(s, f'd{d}', m) for m in range(4)]).mean(0)
        for w in (0.0, 0.25, 0.5, 0.75):
            mix, mix_seed = (1 - w) * new + w * old, (1 - w) * old2 + w * old
            for r in range(5):
                perm = np.random.default_rng(r).permutation(N); ci, ei = perm[:N // 2], perm[N // 2:]; ye = yt[ei]
                S0, S1, S2 = lac(old[ci], yt[ci], old[ei]), lac(mix[ci], yt[ci], mix[ei]), lac(mix_seed[ci], yt[ci], mix_seed[ei])
                rows.append(dict(update=f'+{d}%', w=w, churn=np.any(S0 != S1, 1).mean(), churn_seed_only=np.any(S0 != S2, 1).mean(),
                                 cov=S1[np.arange(len(ye)), ye].mean(), size=S1.sum(1).mean(), acc=(mix.argmax(1) == yt).mean()))
df = pd.DataFrame(rows).groupby(['update', 'w'], sort=False).mean().reset_index(); df['excess'] = df.churn - df.churn_seed_only
print(df.round(3).to_string(index=False))
