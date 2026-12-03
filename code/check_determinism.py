"""Compare v7.1 re-runs (results/raw_r1/<exp>) with the published logs (results/raw/<exp0>): every per-window
field that the v7.0 analysis uses must be identical."""
import json, os, sys, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
FIELDS = ['tp', 'fp', 'fn', 'tn', 'tp1', 'fp1', 'tier', 'esc', 'alarm', 'steps', 'nsel', 'auroc', 'tau', 'sev', 'contam']
SRC = {'cic17': 'real', 'unsw': 'real', 'ton': 'heldout'}


def compare(new_path, old_path):
    a, b = json.load(open(new_path)), json.load(open(old_path))
    bad = []
    for k in FIELDS:
        x, y = np.asarray(a[k], float), np.asarray(b[k], float)
        if x.shape != y.shape or not np.allclose(np.nan_to_num(x, nan=-9), np.nan_to_num(y, nan=-9), rtol=0, atol=1e-9):
            bad.append(k)
    return bad, a['steps_total'], b['steps_total']


if __name__ == '__main__':
    exp = sys.argv[1] if len(sys.argv) > 1 else 'dettest'
    n_ok = n_bad = 0
    for p in sorted(glob.glob(os.path.join(RES, 'raw_r1', exp, '*.json'))):
        f = os.path.basename(p); trace = f.split('_')[0]
        old = os.path.join(RES, 'raw', SRC.get(trace, 'real'), f)
        if not os.path.exists(old):
            continue
        bad, s1, s0 = compare(p, old)
        n_ok += not bad; n_bad += bool(bad)
        if bad or exp == 'dettest':
            print('%-28s %s  steps %s vs %s' % (f, 'IDENTICAL' if not bad else 'DIFFERS in ' + ','.join(bad), s1, s0))
    print('identical: %d   differing: %d' % (n_ok, n_bad))
