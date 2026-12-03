"""External label-free adaptive detectors (v7.1), run on exactly the same streams,
preprocessing, configuration windows, windowing and metrics as the policies in core.run_stream.

* iForestASD  (Ding & Fei 2013): an Isolation Forest (Liu et al. 2008; 100 trees, 256-sample subsamples) fitted on
  the configuration window; the threshold is the configured percentile of its configuration scores. Whenever the
  anomaly rate of a window exceeds u, the forest is re-fitted on that window and the threshold reset to the same
  percentile of its scores. u = 0.10, twice the configured false-alarm rate (the original method leaves u to the user).
* Half-Space Trees (Tan et al. 2011), river implementation with its default settings (10 trees, height 8, reference
  window 250): an ensemble of random half-space trees whose mass profiles are refreshed continuously from the
  stream (test-then-train, one flow at a time). Features are the preprocessed features mapped to [0, 1]; the
  threshold is the configured percentile of the scores on the configuration window and is not changed.

Both are run as published (their own verdicts) and with the GAN-DDA reputation stage applied to their verdicts
(opts['with_reputation']), using the same dictionaries (T, L, majority rule) as every other policy."""
import time
import numpy as np
from core import Dictionaries, _auc_pair, _tpr_at_fpr


def _hst_scores(hst, X, learn=True):
    out = np.empty(len(X))
    for i, row in enumerate(X):
        x = {j: float(v) for j, v in enumerate(row)}
        out[i] = hst.score_one(x)
        if learn:
            hst.learn_one(x)
    return out


def run_ext(policy, cfg, stream, prep, seed, opts):
    rep = opts.get('with_reputation', False)
    dda = Dictionaries(cfg['T'], cfg['L'], majority=cfg.get('bl_majority', True)) if rep else None
    pct = cfg['percentile']
    cX = prep.transform(stream.config_X)
    t0 = time.perf_counter()
    if policy == 'iforestasd':
        from sklearn.ensemble import IsolationForest
        def fit(X):
            return IsolationForest(n_estimators=100, max_samples=min(256, len(X)), random_state=seed, n_jobs=1).fit(X)
        model = fit(cX)
        tau = float(np.percentile(-model.score_samples(cX), pct))
        u = cfg.get('asd_u', 0.10)
    elif policy == 'hst':
        from river.anomaly import HalfSpaceTrees
        hst = HalfSpaceTrees(seed=seed)
        to01 = lambda Z: np.clip((Z + 1.0) / 2.0, 0.0, 1.0)
        cs = _hst_scores(hst, to01(cX), learn=True)            # learn the configuration window first
        tau = float(np.percentile(_hst_scores(hst, to01(cX), learn=False), pct))
    else:
        raise ValueError(policy)
    logs = []; usteps = 0; utime = time.perf_counter() - t0
    n_cat = cfg.get('n_cat', 16)
    for t in range(stream.n_windows):
        w = stream.window(t)
        Xw = prep.transform(w['X']); yw = w['y']; kind = w['kind']; src = w['src']; dst = w['dst']
        tier = 0; wall = 0.0
        if policy == 'iforestasd':
            sc = -model.score_samples(Xw)
        else:
            t1 = time.perf_counter()
            sc = _hst_scores(hst, to01(Xw), learn=not opts.get('hst_frozen', False))   # continuous adaptation is part of scoring
            wall = time.perf_counter() - t1
        s1 = sc > tau
        pred = dda.run_window(src, dst, s1) if rep else s1.copy()
        if rep:
            dda.prune()
        ev = kind != 2
        ye, pe, s1e = yw[ev], pred[ev], s1[ev]
        tp = int(((pe == 1) & (ye == 1)).sum()); fp = int(((pe == 1) & (ye == 0)).sum())
        fn = int(((pe == 0) & (ye == 1)).sum()); tn = int(((pe == 0) & (ye == 0)).sum())
        tp1 = int(((s1e == 1) & (ye == 1)).sum()); fp1 = int(((s1e == 1) & (ye == 0)).sum())
        auroc, auprc = _auc_pair(ye.astype(np.int64), sc[ev])
        tpr01, tpr05 = _tpr_at_fpr(ye.astype(np.int64), sc[ev])
        cat = w['cat']
        cat_n = np.bincount(cat[cat >= 0], minlength=n_cat)[:n_cat]
        cat_tp = np.bincount(cat[(cat >= 0) & pred], minlength=n_cat)[:n_cat]
        arate = float(s1.mean())
        if policy == 'iforestasd' and arate > u:
            t1 = time.perf_counter()
            model = fit(Xw)
            tau = float(np.percentile(-model.score_samples(Xw), pct))
            wall = time.perf_counter() - t1; tier = 3
        utime += wall
        logs.append(dict(tp=tp, fp=fp, fn=fn, tn=tn, tp1=tp1, fp1=fp1, auroc=auroc, auprc=auprc, arate=arate,
                         alarm=int(tier > 0), tier=tier, esc=0, sev=float('nan'), qfrac=0.0, skip=0, steps=0, wall=wall,
                         contam=float('nan'), cover_loss=float('nan'), poison_in=float('nan'), nsel=0,
                         cat_n=cat_n.tolist(), cat_tp=cat_tp.tolist(), tau=float(tau), tpr01=tpr01, tpr05=tpr05))
    return dict(logs=logs, steps=usteps, wall=utime, n_black=len(dda.blacklist) if rep else 0)
