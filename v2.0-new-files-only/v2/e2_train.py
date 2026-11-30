# HAM10000: lesion-disjoint halves vs image-random halves (the MedMNIST-style split), same eval pool.
import argparse, os, time
import numpy as np, torch
from models_v2 import train, predict
ap = argparse.ArgumentParser()
ap.add_argument('--npz', required=True); ap.add_argument('--cond', choices=['lesion', 'image'], required=True)
ap.add_argument('--splits', type=int, default=3); ap.add_argument('--per_half', type=int, default=4)
ap.add_argument('--epochs', type=int, default=10); ap.add_argument('--outdir', required=True)
a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
z = np.load(a.npz, allow_pickle=True); y, L = z['y'], z['lesion']
X = torch.from_numpy(np.ascontiguousarray(z['X'].transpose(0, 3, 1, 2)))
k = int(y.max() + 1); name = 'hamL' if a.cond == 'lesion' else 'hamI'
les = np.unique(L); r0 = np.random.default_rng(0); r0.shuffle(les)
ev_les = les[: int(0.3 * len(les))]                       # fixed evaluation pool: 30% of lesions
ev = np.where(np.isin(L, ev_les))[0]; pool = np.where(~np.isin(L, ev_les))[0]
Xev = X[torch.from_numpy(ev)].pin_memory()
lab = os.path.join(a.outdir, f'{name}_labels.npz')
if not os.path.exists(lab): np.savez_compressed(lab, y_cal=y[ev], y_test=y[ev])
print(name, '| eval images', len(ev), '| pool images', len(pool), flush=True)
for s in range(a.splits):
    rng = np.random.default_rng(1000 + s)
    if a.cond == 'lesion':
        pl = np.unique(L[pool]); rng.shuffle(pl); A = pl[: len(pl) // 2]
        halves = [pool[np.isin(L[pool], A)], pool[~np.isin(L[pool], A)]]
    else:
        p = rng.permutation(pool); halves = [p[: len(p) // 2], p[len(p) // 2:]]
    shared = len(set(L[halves[0]]) & set(L[halves[1]]))
    print(f'split {s}: half sizes {len(halves[0])}/{len(halves[1])}, lesions in both halves: {shared}', flush=True)
    for h in (0, 1):
        idx = np.sort(halves[h])
        todo = [m for m in range(a.per_half) if not os.path.exists(os.path.join(a.outdir, f'{name}_f1_s{s}_h{h}_m{m}.npz'))]
        if not todo: continue
        Xh = X[torch.from_numpy(idx)].pin_memory()
        for m in todo:
            f = os.path.join(a.outdir, f'{name}_f1_s{s}_h{h}_m{m}.npz'); t0 = time.time()
            model = train(10_000 * s + 1_000 * h + m, Xh, y[idx], k, a.epochs, dev)
            pt = predict(model, Xev, dev); tmp = f[:-4] + '_tmp.npz'
            np.savez_compressed(tmp, p_cal=pt.astype(np.float32), p_test=pt.astype(np.float32), n_train=len(idx), epochs=a.epochs, shared_lesions=shared)
            os.replace(tmp, f)
            print(f'{name} split {s} half {h} model {m}: n_train {len(idx)} acc {(pt.argmax(1) == y[ev]).mean():.4f} ({time.time()-t0:.0f}s)', flush=True)
            del model; torch.cuda.empty_cache()
print('done', name)
