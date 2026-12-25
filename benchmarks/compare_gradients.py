"""Compare two grad_all.py output folders: every saved array, exactly and by its largest relative difference, and
the gradient times."""
# Results: benchmarks/results (see its README). Run: python benchmarks/compare_gradients.py BEFORE_DIR AFTER_DIR
import json, os, sys
import numpy as np

A, B = sys.argv[1], sys.argv[2]
sa, sb = json.load(open(os.path.join(A, 'summary.json'))), json.load(open(os.path.join(B, 'summary.json')))
n_same = n_diff = 0
for name in sorted(set(sa) | set(sb)):
    ea, eb = sa.get(name, {}), sb.get(name, {})
    if 'error' in ea or 'error' in eb or name not in sa or name not in sb:
        print('%-45s before: %s | after: %s' % (name, ea.get('error', 'ok')[:50], eb.get('error', 'ok')[:50]))
        continue
    a, b = np.load(os.path.join(A, name + '.npz')), np.load(os.path.join(B, name + '.npz'))
    worst, exact = 0.0, True
    for k in a.files:
        if k.endswith('_seconds'):
            continue
        x, y = np.asarray(a[k]), np.asarray(b[k])
        if x.shape != y.shape:
            exact, worst = False, np.inf
            continue
        if not np.array_equal(x, y, equal_nan=True):
            exact = False
            d = np.abs(x - y) / np.maximum(np.abs(x), 1e-300)
            worst = max(worst, float(np.nanmax(d)))
    n_same += exact
    n_diff += not exact
    print('%-45s %3d free  %s  gradient %.3f -> %.3f s'
          % (name, ea['n_free'], 'identical' if exact else 'DIFFERENT (max rel %.1e)' % worst, ea['seconds'], eb['seconds']))
print('identical: %d, different: %d' % (n_same, n_diff))
