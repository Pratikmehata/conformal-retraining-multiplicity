# Experiment 2 follow-up: paired bootstrap CI for (lesion-disjoint - image-random) cross-half disagreement at K=4.
# Usage: python v2/e2_lesion_vs_image_ci.py <folder with hamL_* and hamI_* model files>
import sys, numpy as np
O = sys.argv[1]
def quant(s, a=0.1):
    n = len(s); return np.sort(s)[min(int(np.ceil((n + 1) * (1 - a))) - 1, n - 1)]
def lac(pc, yc, pt): return (1 - pt) <= quant(1 - pc[np.arange(len(yc)), yc])
yt = np.load(f'{O}/hamL_labels.npz')['y_test']; N = len(yt)
perm = np.random.default_rng(0).permutation(N); ci, ei = perm[:N // 2], perm[N // 2:]
D = {}
for name in ('hamL', 'hamI'):
    D[name] = []
    for s in range(3):
        P = [np.stack([np.load(f'{O}/{name}_f1_s{s}_h{h}_m{m}.npz')['p_test'] for m in range(4)]).mean(0) for h in (0, 1)]
        A, B = [lac(p[ci], yt[ci], p[ei]) for p in P]
        D[name].append(np.any(A != B, 1).astype(float))
    print(name, 'cross K=4 per split:', [round(d.mean(), 3) for d in D[name]])
rng = np.random.default_rng(1); diffs = []
for _ in range(5000):
    i = rng.integers(0, len(ei), len(ei)); sL, sI = rng.integers(0, 3, 3), rng.integers(0, 3, 3)
    diffs.append(np.mean([D['hamL'][s][i].mean() for s in sL]) - np.mean([D['hamI'][s][i].mean() for s in sI]))
obs = np.mean([d.mean() for d in D['hamL']]) - np.mean([d.mean() for d in D['hamI']])
print('lesion - image, cross K=4: %.3f  95%% CI [%.3f, %.3f]' % (obs, *np.percentile(diffs, [2.5, 97.5])))
