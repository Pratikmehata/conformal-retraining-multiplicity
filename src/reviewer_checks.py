# CIs for the cross-minus-within gap, flip decomposition, temperature-scaling check.
# Usage: python src/reviewer_checks.py <folder with step3/ and step3_densenet/>
import glob, re, os, itertools, numpy as np, pandas as pd
import sys
W = sys.argv[1] if len(sys.argv) > 1 else '.'  # folder holding step3/ and/or step3_densenet/
RUNS = [('resnet18', W + '/step3', n) for n in ('derma', 'blood', 'organa', 'path')] + \
       [('densenet121', W + '/step3_densenet', n) for n in ('derma', 'blood')]
RUNS = [r for r in RUNS if os.path.exists(f'{r[1]}/{r[2]}_labels.npz')]; print('running on:', [(x, n) for x, _, n in RUNS])
ALPHA, REPS, BOOT = 0.1, 5, 2000

def quant(s, a=ALPHA):
    n = len(s); return np.sort(s)[min(int(np.ceil((n + 1) * (1 - a))) - 1, n - 1)]
def lac(pc, yc, pt):
    return (1 - pt) <= quant(1 - pc[np.arange(len(yc)), yc])
def softmax_T(logp, T):
    z = logp / T; z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
def fit_T(p, y):
    L = np.log(np.clip(p, 1e-12, 1)); best = None
    for T in np.exp(np.linspace(np.log(0.25), np.log(4), 61)):
        nll = -np.log(softmax_T(L, T)[np.arange(len(y)), y] + 1e-12).mean()
        if best is None or nll < best[0]: best = (nll, T)
    return best[1]
def load(outdir, name):
    pat = re.compile(rf'^{name}_f1_s(\d+)_h([01])_m(\d+)\.npz$'); F = {}
    for p in glob.glob(f'{outdir}/{name}_f1_s*.npz'):
        m = pat.match(os.path.basename(p))
        if m: F.setdefault(int(m[1]), {0: {}, 1: {}})[int(m[2])][int(m[3])] = p
    yt = np.load(f'{outdir}/{name}_labels.npz')['y_test']; out = {}
    for s, hm in sorted(F.items()):
        ms = sorted(set(hm[0]) & set(hm[1]))
        if len(ms) >= 4:
            out[s] = {h: np.stack([np.load(hm[h][m])['p_test'] for m in ms[:4]]) for h in (0, 1)}
    return out, yt

rows = []
for arch, outdir, name in RUNS:
    P, yt = load(outdir, name); N = len(yt)
    gaps = {}   # split -> per-point (cross2, within2) on rep 0, for the bootstrap
    acc = {k: [] for k in ('c2', 'w2', 'any', 'empty', 'size', 'swap', 'ts_T', 'ts_c4', 'ts_w2', 'ts_cov')}
    for s, PT in P.items():
        for r in range(REPS):
            perm = np.random.default_rng(r).permutation(N); ci, ei = perm[: N // 2], perm[N // 2:]
            yc, ye = yt[ci], yt[ei]
            S2 = {h: [lac(PT[h][g:g+2, ci].mean(0), yc, PT[h][g:g+2, ei].mean(0)) for g in (0, 2)] for h in (0, 1)}
            c2 = np.mean([np.any(a != b, 1) for a in S2[0] for b in S2[1]], 0)
            w2 = np.mean([np.any(S2[h][0] != S2[h][1], 1) for h in (0, 1)], 0)
            acc['c2'].append(c2.mean()); acc['w2'].append(w2.mean())
            if r == 0: gaps[s] = (c2, w2)
            A, B = [lac(PT[h][:, ci].mean(0), yc, PT[h][:, ei].mean(0)) for h in (0, 1)]
            d = np.any(A != B, 1); na, nb = A.sum(1), B.sum(1)
            emp = d & ((na == 0) ^ (nb == 0)); siz = d & ~emp & (na != nb); swp = d & (na == nb)
            acc['any'].append(d.mean()); acc['empty'].append(emp.mean()); acc['size'].append(siz.mean()); acc['swap'].append(swp.mean())
            # temperature scaling: fit T on one half of the calibration half, conformal on the other half
            ct, cc = ci[: len(ci) // 2], ci[len(ci) // 2:]
            def ts_sets(Pm):
                T = fit_T(Pm[:, ct].mean(0), yt[ct])
                Lc, Le = np.log(np.clip(Pm[:, cc].mean(0), 1e-12, 1)), np.log(np.clip(Pm[:, ei].mean(0), 1e-12, 1))
                return lac(softmax_T(Lc, T), yt[cc], softmax_T(Le, T)), T
            (A4, Ta), (B4, Tb) = ts_sets(PT[0]), ts_sets(PT[1])
            W0 = [ts_sets(PT[0][g:g+2])[0] for g in (0, 2)]; W1 = [ts_sets(PT[1][g:g+2])[0] for g in (0, 2)]
            acc['ts_T'].append((Ta + Tb) / 2); acc['ts_c4'].append(np.any(A4 != B4, 1).mean())
            acc['ts_w2'].append(np.mean([np.any(W0[0] != W0[1], 1).mean(), np.any(W1[0] != W1[1], 1).mean()]))
            acc['ts_cov'].append(np.mean([A4[np.arange(len(ye)), ye].mean(), B4[np.arange(len(ye)), ye].mean()]))
    # hierarchical bootstrap (splits, then evaluation points), rep 0
    rng = np.random.default_rng(123); keys = list(gaps); bg, br = [], []
    for _ in range(BOOT):
        cs, ws = [], []
        for s in rng.choice(keys, len(keys)):
            c, w = gaps[s]; i = rng.integers(0, len(c), len(c)); cs.append(c[i].mean()); ws.append(w[i].mean())
        bg.append(np.mean(cs) - np.mean(ws)); br.append(np.mean(cs) / np.mean(ws))
    m = {k: np.mean(v) for k, v in acc.items()}
    rows.append(dict(arch=arch, dataset=name, splits=len(P), cross2=m['c2'], within2=m['w2'], gap=m['c2'] - m['w2'],
                     gap_lo=np.percentile(bg, 2.5), gap_hi=np.percentile(bg, 97.5), ratio=m['c2'] / m['w2'],
                     ratio_lo=np.percentile(br, 2.5), ratio_hi=np.percentile(br, 97.5),
                     flip_any_K4=m['any'], flip_empty=m['empty'], flip_size=m['size'], flip_swap=m['swap'],
                     TS_T=m['ts_T'], TS_cross4=m['ts_c4'], TS_within2=m['ts_w2'], TS_cov=m['ts_cov']))
    print('done', arch, name, flush=True)
df = pd.DataFrame(rows); df.to_csv(W + '/reviewer_fixes_' + '_'.join(sorted({x for x, _, _ in RUNS})) + '.csv', index=False)
pd.set_option('display.width', 250)
print(df[['arch', 'dataset', 'splits', 'cross2', 'within2', 'gap', 'gap_lo', 'gap_hi', 'ratio', 'ratio_lo', 'ratio_hi']].round(3).to_string(index=False)); print()
print(df[['arch', 'dataset', 'flip_any_K4', 'flip_empty', 'flip_size', 'flip_swap']].round(3).to_string(index=False)); print()
print(df[['arch', 'dataset', 'TS_T', 'TS_cross4', 'TS_within2', 'TS_cov']].round(3).to_string(index=False))
