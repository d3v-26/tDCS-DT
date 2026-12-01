"""Recompute regression-ECE variants on saved test predictions (comparison with the paper's Eq. 2)."""
import glob, os, sys, numpy as np, nibabel as nib
res, cache = sys.argv[1], sys.argv[2]
rows = {}
for f in sorted(glob.glob(os.path.join(res, '*_output_J.nii.gz'))):
    name = os.path.basename(f)[:-len('_output_J.nii.gz')]
    sid, mont = name.split('_', 1)
    p = np.asarray(nib.load(f).dataobj, dtype=np.float64).ravel()
    t = np.minimum(np.load(os.path.join(cache, 'Test', f'{sid}_J_{mont}.npy')).astype(np.float64).ravel(), 3.0)
    e = np.abs(p - t); M = 10
    edges = np.linspace(p.min(), p.max(), M + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, M - 1)
    cnt = np.bincount(idx, minlength=M); se = np.bincount(idx, e, M)
    sp = np.bincount(idx, p, M); st = np.bincount(idx, t, M); ne = cnt > 0
    ours = (se[ne] / cnt[ne]).mean()
    # original numpy: bins [b_i, b_i+1) (max voxel excluded), empty bins = 0, last bin dropped, equal weights
    orig = np.zeros(M)
    for i in range(M):
        m = (p >= edges[i]) & (p < edges[i + 1])
        if m.any(): orig[i] = e[m].mean()
    orig = orig[:M - 1].mean()
    eq2 = (cnt[ne] / p.size * np.abs(sp[ne] / cnt[ne] - st[ne] / cnt[ne])).sum()   # |B|/N * |mean pred - mean target|
    old = t.size == 256 ** 3
    rows[name] = (old, ours, orig, eq2)
    print(f'{name} old={old} ours={ours:.5f} orig_numpy={orig:.5f} eq2_countweighted={eq2:.5f}', flush=True)
for g, sel in (('All', lambda o: True), ('Old', lambda o: o), ('Young', lambda o: not o)):
    v = np.array([r[1:] for r in rows.values() if sel(r[0])])
    print(f'{g} (n={len(v)}): ours={v[:,0].mean():.5f} orig_numpy={v[:,1].mean():.5f} eq2_countweighted={v[:,2].mean():.5f}')
