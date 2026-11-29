import glob, re, os, sys, itertools
import numpy as np, pandas as pd
outdir = sys.argv[1]; ALPHA = 0.1; REPS = 5
def quant(s, a=ALPHA):
    n = len(s); return np.sort(s)[min(int(np.ceil((n + 1) * (1 - a))) - 1, n - 1)]
def scores(p, method, lam=0.01, kreg=1):
    p = p.astype(np.float64)
    if method == 'lac': return 1 - p
    order = np.argsort(-p, 1); ps = np.take_along_axis(p, order, 1); cum = np.cumsum(ps, 1) - ps
    cum = cum + lam * np.maximum(np.arange(1, p.shape[1] + 1) - kreg, 0)
    sc = np.empty_like(p); np.put_along_axis(sc, order, cum, 1); return sc
def sets(pc, yc, pt, method):
    q = quant(scores(pc, method)[np.arange(len(yc)), yc]); return scores(pt, method) <= q
def dis(A, B): return np.any(A != B, 1).mean()
def cov(S, y): return S[np.arange(len(y)), y].mean() if len(y) else np.nan
pat = re.compile(r'^(?P<name>.+)_f(?P<frac>[0-9.]+)_s(?P<s>\d+)_h(?P<h>[01])_m(?P<m>\d+)\.npz$')
files = {}
for p in glob.glob(os.path.join(outdir, '*.npz')):
    mt = pat.match(os.path.basename(p))
    if mt: files.setdefault((mt['name'], float(mt['frac']), int(mt['s'])), {0: {}, 1: {}})[int(mt['h'])][int(mt['m'])] = p
rows, frows = [], []
for (name, frac, s), hm in sorted(files.items()):
    ms = sorted(set(hm[0]) & set(hm[1])); M = len(ms)
    if M == 0: continue
    lab = np.load(os.path.join(outdir, f'{name}_labels.npz')); yt = lab['y_test']
    PT = {h: np.stack([np.load(hm[h][m])['p_test'] for m in ms]) for h in (0, 1)}
    ntr = int(np.load(hm[0][ms[0]])['n_train']); N = len(yt)
    acc = np.mean([(PT[h][i].argmax(1) == yt).mean() for h in (0, 1) for i in range(M)])
    for r in range(REPS):
        perm = np.random.default_rng(r).permutation(N); ci, ei = perm[: N // 2], perm[N // 2:]
        CP = {h: PT[h][:, ci] for h in (0, 1)}; EP = {h: PT[h][:, ei] for h in (0, 1)}; ycal, yev = yt[ci], yt[ei]
        for method in ('lac', 'apsx'):
            for K in (1, 2, 4):
                if K > M: continue
                G = M // K
                S = {h: [sets(CP[h][g*K:(g+1)*K].mean(0), ycal, EP[h][g*K:(g+1)*K].mean(0), method) for g in range(G)] for h in (0, 1)}
                wp = [dis(x, z) for h in (0, 1) for x, z in itertools.combinations(S[h], 2)]
                allS = S[0] + S[1]
                rows.append(dict(dataset=name, split=s, rep=r, method=method, K=K, n_train_half=ntr, acc=acc,
                                 cross=np.mean([dis(x, z) for x in S[0] for z in S[1]]), within=np.mean(wp) if wp else np.nan,
                                 cov=np.mean([cov(x, yev) for x in allS]), size=np.mean([x.sum(1).mean() for x in allS])))
            if method == 'lac':
                P = {h: EP[h].mean(0) for h in (0, 1)}
                Sf = {h: sets(CP[h].mean(0), ycal, P[h], 'lac') for h in (0, 1)}
                dx = np.any(Sf[0] != Sf[1], 1); n = len(yev)
                for h in (0, 1):
                    H = -(P[h] * np.log(P[h] + 1e-12)).sum(1); order = np.argsort(-H, kind='stable')
                    for fr in (0.0, 0.1, 0.2, 0.3, 0.5):
                        nf = int(fr * n); kept, flg = order[nf:], order[:nf]
                        frows.append(dict(dataset=name, flag_frac=fr, residual=dx[kept].mean(),
                                          cov_kept=cov(Sf[h][kept], yev[kept]), cov_flagged=cov(Sf[h][flg], yev[flg]) if nf else np.nan))
df, fl = pd.DataFrame(rows), pd.DataFrame(frows)
summ = df.groupby(['dataset', 'method', 'K']).agg(n_splits=('split', 'nunique'), n_train_half=('n_train_half', 'first'),
    acc=('acc', 'mean'), cross=('cross', 'mean'), cross_std=('cross', 'std'), within=('within', 'mean'),
    cov=('cov', 'mean'), size=('size', 'mean')).reset_index()
fsum = fl.groupby(['dataset', 'flag_frac']).agg(residual=('residual', 'mean'), cov_kept=('cov_kept', 'mean'),
    cov_flagged=('cov_flagged', 'mean')).reset_index()
summ.to_csv(os.path.join(outdir, 'summary_densenet.csv'), index=False)
fsum.to_csv(os.path.join(outdir, 'flag_densenet.csv'), index=False)
pd.set_option('display.width', 250)
print(summ.round(3).to_string(index=False)); print(); print(fsum.round(3).to_string(index=False))
