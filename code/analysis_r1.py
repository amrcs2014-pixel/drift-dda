"""v7.1 analyses. Reads the v7.0 run logs (results/raw) and the v7.1 runs (results/raw_r1,
results/raw_r1_timing) and writes results/results_r1.json, the source of every v7.1 number.

Fixed before the analysis (3 Dec 2026): equivalence margin |Delta F1| <= 0.02, TOST at alpha = 0.05 on paired
per-configuration differences; moving-block bootstrap over windows (block 20) for period dependence."""
import glob, json, os, sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
RAW, RAW1, RAWT = os.path.join(RES, 'raw'), os.path.join(RES, 'raw_r1'), os.path.join(RES, 'raw_r1_timing')
MARGIN = 0.02
SEEDS = range(10)
TRACES = ['unsw', 'cic17', 'ton', 'cic18']
TIER_T2, TIER_T3 = 1.5, 3.0


# ----------------------------------------------------------------------------- loading
def load(root, exp, tag, seeds=SEEDS):
    out = []
    for s in seeds:
        p = os.path.join(root, exp, '%s__s%d.json' % (tag, s))
        if os.path.exists(p):
            out.append(json.load(open(p)))
    return out


def main_runs(trace, policy):
    """Main-result runs with measurement-only logging (bit-identical to the published ones)."""
    if trace == 'cic18':
        return load(RAW1, 'cic18', 'cic18_%s' % policy)
    return load(RAW1, 'realx', '%s_%s' % (trace, policy))


# ----------------------------------------------------------------------------- metrics of one run
def f1(tp, fp, fn):
    return 2 * tp / max(1, 2 * tp + fp + fn)


def pooled(r, idx=None):
    a = {k: np.asarray(r[k], float) for k in ('tp', 'fp', 'fn', 'tn', 'tp1', 'fp1')}
    if idx is not None:
        a = {k: v[idx] for k, v in a.items()}
    tp, fp, fn, tn, tp1, fp1 = (a[k].sum() for k in ('tp', 'fp', 'fn', 'tn', 'tp1', 'fp1'))
    P = tp + fn
    return dict(f1=f1(tp, fp, fn), prec=tp / max(1, tp + fp), rec=tp / max(1, P), fpr=fp / max(1, fp + tn),
                f1_s1=f1(tp1, fp1, P - tp1), rec_s1=tp1 / max(1, P), fp=fp, tn=tn)


def nanmean(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else float('nan')


def analyst(r):
    """Quantities an analyst recognises."""
    wd = np.asarray(r['window_day']); fp = np.asarray(r['fp'], float); tp = np.asarray(r['tp'], float)
    fn = np.asarray(r['fn'], float); tn = np.asarray(r['tn'], float)
    days = sorted(set(wd.tolist()))
    fp_day = [fp[wd == d].sum() for d in days]
    ben_day = [(fp + tn)[wd == d].sum() for d in days]
    rec_day = [tp[wd == d].sum() / max(1, (tp + fn)[wd == d].sum()) for d in days if (tp + fn)[wd == d].sum() >= 50]
    hosts = r.get('day_fp_hosts', {}); bh = r.get('day_ben_hosts', {})
    host_share = [hosts.get(str(d), 0) / max(1, bh.get(str(d), 0)) for d in days if bh.get(str(d), 0)]
    return dict(fp_per_day=float(np.mean(fp_day)), fp_per_1k_benign=float(1000 * sum(fp_day) / max(1, sum(ben_day))),
                hosts_per_day=float(np.mean([hosts.get(str(d), 0) for d in days])) if hosts else float('nan'),
                host_share=float(np.mean(host_share)) if host_share else float('nan'),
                tpr01=nanmean(r.get('tpr01', [np.nan])), tpr05=nanmean(r.get('tpr05', [np.nan])),
                rec_day_min=float(np.min(rec_day)) if rec_day else float('nan'),
                rec_day_mean=float(np.mean(rec_day)) if rec_day else float('nan'))


def tier_of(sig):
    return 1 if sig < TIER_T2 else (2 if sig < TIER_T3 else 3)


def gate_validity(r):
    """The gate statistic on the trusted proxy vs. the same statistic on all true-benign flows."""
    sp = np.asarray(r['sig_proxy'], float); st = np.asarray(r['sig_true'], float)
    ok = np.isfinite(sp) & np.isfinite(st)
    al = np.asarray(r['alarm']) > 0
    out = dict(n_windows=int(ok.sum()), ratio_median=float(np.median(sp[ok] / st[ok])) if ok.any() else float('nan'),
               spearman=float(stats.spearmanr(sp[ok], st[ok]).correlation) if ok.sum() > 5 else float('nan'),
               cov=nanmean(r['proxy_cov']), pur=nanmean(r['proxy_pur']))
    a = ok & al
    if a.any():
        tp_ = np.array([tier_of(x) for x in sp[a]]); tt = np.array([tier_of(x) for x in st[a]])
        out.update(n_alarms=int(a.sum()), tier_agree=float((tp_ == tt).mean()), tier_under=float((tp_ < tt).mean()),
                   tier_over=float((tp_ > tt).mean()), ratio_at_alarm=float(np.median(sp[a] / st[a])))
    else:
        out.update(n_alarms=0)
    # top decile of true inflation: does the proxy keep up when drift is strongest?
    if ok.sum() >= 20:
        hi = ok & (st >= np.quantile(st[ok], 0.9))
        out['ratio_top_decile'] = float(np.median(sp[hi] / st[hi]))
    return out


def verification(r):
    """Verification periods that overlap attack traffic."""
    v = np.asarray(r.get('verif', []), int); att = np.asarray(r.get('att_share', []), float)
    if not len(v) or v.sum() == 0:
        return dict(n_periods=0)
    periods = []; cur = []
    for t, x in enumerate(v):
        if x:
            cur.append(t)
        elif cur:
            periods.append(cur); cur = []
    if cur:
        periods.append(cur)
    mx = [att[p].max() for p in periods]
    return dict(n_periods=len(periods), share_any=float(np.mean([m >= 0.01 for m in mx])),
                share_10=float(np.mean([m >= 0.10 for m in mx])), share_50=float(np.mean([m >= 0.50 for m in mx])))


# ----------------------------------------------------------------------------- aggregation helpers
def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return dict(mean=float(np.mean(x)) if len(x) else float('nan'), ci=float('nan'), n=len(x))
    return dict(mean=float(x.mean()), ci=float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))), n=len(x),
                median=float(np.median(x)), min=float(x.min()), max=float(x.max()))


def summarize(runs, with_analyst=True):
    if not runs:
        return None
    P = [pooled(r) for r in runs]
    out = {k: ci([p[k] for p in P]) for k in ('f1', 'prec', 'rec', 'fpr', 'f1_s1')}
    out['auroc'] = ci([nanmean(r['auroc']) for r in runs]); out['auprc'] = ci([nanmean(r['auprc']) for r in runs])
    out['steps'] = ci([r['steps_total'] for r in runs]); out['wall'] = ci([r['wall_total'] for r in runs])
    out['runtime'] = ci([r.get('runtime', np.nan) for r in runs])
    for k in (1, 2, 3):
        out['t%d' % k] = ci([int((np.asarray(r['tier']) == k).sum()) for r in runs])
    out['n'] = len(runs)
    out['f1_values'] = [p['f1'] for p in P]
    if with_analyst and 'window_day' in runs[0]:
        A = [analyst(r) for r in runs]
        for k in A[0]:
            out[k] = ci([a[k] for a in A])
    return out


def paired(a_runs, b_runs, block=20, B=2000, seed=0):
    """Paired comparison of policy a against b (same configurations): per-configuration F1 differences with a 95% CI,
    TOST equivalence at the pre-stated margin, Wilcoxon p, and a moving-block bootstrap over windows of the pooled
    difference (counts summed over configurations), plus leave-one-day-out differences."""
    sa = {r['job']['seed']: r for r in a_runs}; sb = {r['job']['seed']: r for r in b_runs}
    common = sorted(set(sa) & set(sb))
    if len(common) < 3:
        return None
    d = np.array([pooled(sa[s])['f1'] - pooled(sb[s])['f1'] for s in common])
    n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n)
    lo95, hi95 = m - stats.t.ppf(0.975, n - 1) * se, m + stats.t.ppf(0.975, n - 1) * se
    lo90, hi90 = m - stats.t.ppf(0.95, n - 1) * se, m + stats.t.ppf(0.95, n - 1) * se
    try:
        pw = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        pw = float('nan')
    out = dict(n=n, diff=float(m), lo95=float(lo95), hi95=float(hi95), lo90=float(lo90), hi90=float(hi90),
               equivalent=bool(lo90 > -MARGIN and hi90 < MARGIN), wilcoxon_p=pw,
               a_better=bool(lo95 > 0), b_better=bool(hi95 < 0))
    # moving-block bootstrap over windows
    def tot(runs):
        T = {k: np.sum([np.asarray(r[k], float) for r in runs], 0) for k in ('tp', 'fp', 'fn')}
        return T
    Ta, Tb = tot([sa[s] for s in common]), tot([sb[s] for s in common])
    nw = len(Ta['tp']); rng = np.random.RandomState(seed); nb = int(np.ceil(nw / block))
    diffs = []
    for _ in range(B):
        starts = rng.randint(0, max(1, nw - block + 1), size=nb)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:nw]
        diffs.append(f1(Ta['tp'][idx].sum(), Ta['fp'][idx].sum(), Ta['fn'][idx].sum())
                     - f1(Tb['tp'][idx].sum(), Tb['fp'][idx].sum(), Tb['fn'][idx].sum()))
    out['boot_lo'], out['boot_hi'] = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    out['pooled_diff'] = float(f1(Ta['tp'].sum(), Ta['fp'].sum(), Ta['fn'].sum()) - f1(Tb['tp'].sum(), Tb['fp'].sum(), Tb['fn'].sum()))
    wd = np.asarray(sa[common[0]].get('window_day', []))
    if len(wd):
        lodo = []
        for dd in sorted(set(wd.tolist())):
            keep = wd != dd
            lodo.append(f1(Ta['tp'][keep].sum(), Ta['fp'][keep].sum(), Ta['fn'][keep].sum())
                        - f1(Tb['tp'][keep].sum(), Tb['fp'][keep].sum(), Tb['fn'][keep].sum()))
        out['lodo_min'], out['lodo_max'] = float(min(lodo)), float(max(lodo))
    return out


# ----------------------------------------------------------------------------- sections
POL_MAIN = ['static', 'periodic', 'detect', 'tier1', 'tier2', 'gated', 'ssf']


def sec_main():
    out = {}
    for tr in TRACES:
        for p in POL_MAIN:
            s = summarize(main_runs(tr, p))
            if s:
                out['%s_%s' % (tr, p)] = s
    return out


def sec_paired():
    out = {}
    for tr in TRACES:
        g = main_runs(tr, 'gated')
        for b in ['detect', 'static', 'tier1', 'tier2', 'periodic', 'ssf']:
            r = paired(g, main_runs(tr, b))
            if r:
                out['%s_gated_vs_%s' % (tr, b)] = r
        for ext in ['iforestasd+rep', 'hst+rep', 'iforestasd', 'hst']:
            r = paired(g, load(RAW1, 'ext', '%s_%s' % (tr, ext)))
            if r:
                out['%s_gated_vs_%s' % (tr, ext)] = r
        # every adaptive policy against the static detector (is the static detector ever beaten?)
        st = main_runs(tr, 'static')
        for p in ['periodic', 'detect', 'tier1', 'tier2']:
            r = paired(main_runs(tr, p), st)
            if r:
                out['%s_%s_vs_static' % (tr, p)] = r
    return out


def sec_gate():
    out = {}
    for tr in TRACES:
        for p in ['gated', 'static', 'detect']:
            runs = main_runs(tr, p)
            runs = [r for r in runs if 'sig_proxy' in r]
            if not runs:
                continue
            G = [gate_validity(r) for r in runs]
            out['%s_%s' % (tr, p)] = {k: ci([g.get(k, np.nan) for g in G]) for k in G[0]}
    return out


def sec_verify():
    out = {}
    for tr in TRACES:
        for p in ['gated', 'detect', 'tier1', 'tier2']:
            runs = [r for r in main_runs(tr, p) if 'verif' in r]
            if runs:
                V = [verification(r) for r in runs]
                out['%s_%s' % (tr, p)] = {k: ci([v.get(k, np.nan) for v in V]) for k in ('n_periods', 'share_any', 'share_10', 'share_50')}
        for v in [1, 3, 5]:
            runs = load(RAW1, 'verify', '%s_v%d' % (tr, v))
            s = summarize(runs)
            if s:
                out['%s_gated_v%d' % (tr, v)] = s
                r = paired(runs, main_runs(tr, 'gated'))
                if r:
                    out['%s_gated_v%d_vs_v2' % (tr, v)] = r
                r = paired(runs, main_runs(tr, 'detect'))
                if r:
                    out['%s_gated_v%d_vs_detect' % (tr, v)] = r
    return out


ABL = ['full', 'no_gating', 'no_escalation', 'no_cooldown', 'no_replay', 'no_reputation', 'no_majority', 'no_surge',
       'no_defer', 'rule_base', 'tau_v6', 'severity_v6']


def sec_ablation():
    out = {}
    for tr in TRACES:
        for a in ABL:
            runs = load(RAW, 'ablation', '%s_%s' % (tr, a), range(5)) + load(RAW1, 'ablation10', '%s_%s' % (tr, a))
            s = summarize(runs, with_analyst=False)
            if s:
                out['%s_%s' % (tr, a)] = s
        full = load(RAW, 'ablation', '%s_full' % tr, range(5)) + load(RAW1, 'ablation10', '%s_full' % tr)
        for a in ABL[1:]:
            runs = load(RAW, 'ablation', '%s_%s' % (tr, a), range(5)) + load(RAW1, 'ablation10', '%s_%s' % (tr, a))
            r = paired(runs, full, B=500)
            if r:
                out['%s_%s_vs_full' % (tr, a)] = r
    return out


def sec_variants():
    out = {}
    specs = [('q99', ['static', 'tier1', 'tier2', 'detect', 'gated'], '%s_%s'),
             ('cleancfg', ['static', 'tier1', 'detect', 'gated'], '%s_%s'),
             ('ae', ['static', 'periodic', 'detect', 'tier1', 'tier2', 'gated'], '%s_%s')]
    for exp, pols, fmt in specs:
        for tr in TRACES:
            for p in pols:
                s = summarize(load(RAW1, exp, fmt % (tr, p)))
                if s:
                    out['%s_%s_%s' % (exp, tr, p)] = s
            if exp == 'ae':
                g = load(RAW1, 'ae', '%s_gated' % tr)
                for b in ['detect', 'static', 'tier1', 'tier2', 'periodic']:
                    r = paired(g, load(RAW1, 'ae', '%s_%s' % (tr, b)))
                    if r:
                        out['ae_%s_gated_vs_%s' % (tr, b)] = r
    for tr in ['ton', 'cic18']:
        for p in ['static', 'tier1', 'detect', 'gated']:
            s = summarize(load(RAW1, 'lscale', '%s_L200_%s' % (tr, p)))
            if s:
                out['lscale_%s_%s' % (tr, p)] = s
    # paired comparisons of DRIFT-DDA within each sensitivity variant
    for exp, fmt, trs, bs in [('q99', '%s_%s', TRACES, ['static', 'tier1', 'tier2', 'detect']),
                              ('cleancfg', '%s_%s', TRACES, ['static', 'tier1', 'detect']),
                              ('lscale', '%s_L200_%s', ['ton', 'cic18'], ['static', 'tier1', 'detect'])]:
        for tr in trs:
            g = load(RAW1, exp, fmt % (tr, 'gated'))
            for b in bs:
                r = paired(g, load(RAW1, exp, fmt % (tr, b)))
                if r:
                    out['%s_%s_gated_vs_%s' % (exp, tr, b)] = r
    for tr in TRACES:
        for p in ['iforestasd', 'hst', 'iforestasd+rep', 'hst+rep']:
            s = summarize(load(RAW1, 'ext', '%s_%s' % (tr, p)))
            if s:
                out['ext_%s_%s' % (tr, p)] = s
        # learning Half-Space Trees: per-window AUROC where attacks are a minority / the majority of the flows
        runs = load(RAW1, 'ext', '%s_hst' % tr)
        if runs:
            mino, majo = [], []
            for r in runs:
                for i in range(len(r['tp'])):
                    n = r['tp'][i] + r['fp'][i] + r['fn'][i] + r['tn'][i]
                    a, au = r['tp'][i] + r['fn'][i], r['auroc'][i]
                    if n and au is not None and au == au:
                        (majo if a / n > 0.5 else mino).append(au)
            out['hstwin_%s' % tr] = dict(auroc_minority=float(np.mean(mino)) if mino else None, n_minority=len(mino),
                                         auroc_majority=float(np.mean(majo)) if majo else None, n_majority=len(majo))
    for tr in ['cic17', 'ton', 'cic18']:
        s = summarize(load(RAW1, 'hstfrozen', '%s_hst-frozen' % tr, range(3)))
        if s:
            out['hstfrozen_%s' % tr] = s
    for tr in TRACES:
        o = load(RAW1, 'oracle', '%s_gated-oracle' % tr)
        s = summarize(o)
        if s:
            out['oracle_%s' % tr] = s
            r = paired(main_runs(tr, 'gated'), o)
            if r:
                out['oracle_%s_gated_vs_oracle' % tr] = r
    for tr in ['cic18']:
        for p in ['static', 'detect', 'tier1', 'tier2', 'gated']:
            s = summarize(load(RAW1, 'cic18', 'cic18_rot1.0_%s' % p, range(5)))
            if s:
                out['rot_cic18_%s' % p] = s
    return out


def sec_synreal():
    out = {}
    pols = ['static', 'periodic', 'detect', 'tier1', 'tier2', 'gated']
    for drift in ['none', 'abrupt', 'gradual', 'recurring', 'novel']:
        for rot in [0, 1]:
            for p in pols:
                runs = load(RAW1, 'synreal', 'hard_%s_rot%d_%s' % (drift, rot, p))
                if not runs:
                    continue
                post = []
                for r in runs:
                    dp = (r.get('drift_points') or [len(r['tp'])])[0]
                    idx = np.arange(dp, len(r['tp'])) if drift != 'none' else np.arange(len(r['tp']))
                    post.append(pooled(r, idx))
                # threshold-free model quality after the drift: per-window AUROC and AUPRC, averaged per run
                dps = [(r.get('drift_points') or [0])[0] if drift != 'none' else 0 for r in runs]
                au = [nanmean(r['auroc'][d:]) for r, d in zip(runs, dps)]
                ap = [nanmean(r['auprc'][d:]) for r, d in zip(runs, dps)]
                out['hard_%s_rot%d_%s' % (drift, rot, p)] = dict(
                    post_f1=ci([q['f1'] for q in post]), post_f1_s1=ci([q['f1_s1'] for q in post]),
                    post_rec_s1=ci([q['rec_s1'] for q in post]),
                    post_fpr_s1=ci([float(np.asarray(r['fp1'], float)[d:].sum()) / max(1.0, q['fp'] + q['tn'])
                                    for r, q, d in zip(runs, post, dps)]),
                    post_fpr=ci([q['fpr'] for q in post]), post_auroc=ci(au), post_auprc=ci(ap),
                    steps=ci([r['steps_total'] for r in runs]), n=len(runs),
                    _by_seed={int(r['job']['seed']): float(q['f1']) for r, q in zip(runs, post)},
                    _by_seed_s1={int(r['job']['seed']): float(q['f1_s1']) for r, q in zip(runs, post)},
                    _by_seed_auroc={int(r['job']['seed']): float(a) for r, a in zip(runs, au)})
            # paired post-drift differences of DRIFT-DDA against every other policy (same seeds)
            g = out.get('hard_%s_rot%d_gated' % (drift, rot))
            for b in pols[:-1]:
                o = out.get('hard_%s_rot%d_%s' % (drift, rot, b))
                if not g or not o:
                    continue
                for bs, suf in (('_by_seed', ''), ('_by_seed_s1', '_s1'), ('_by_seed_auroc', '_auroc')):
                    common = sorted(set(g[bs]) & set(o[bs]))
                    d = np.array([g[bs][k] - o[bs][k] for k in common])
                    if len(d) < 3:
                        continue
                    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
                    t95, t90 = stats.t.ppf(0.975, len(d) - 1), stats.t.ppf(0.95, len(d) - 1)
                    out['hard_%s_rot%d_gated_vs_%s%s' % (drift, rot, b, suf)] = dict(
                        n=len(d), diff=float(m), lo95=float(m - t95 * se), hi95=float(m + t95 * se),
                        equivalent=bool(m - t90 * se > -MARGIN and m + t90 * se < MARGIN))
    for v in out.values():
        for bs in ('_by_seed', '_by_seed_s1', '_by_seed_auroc'):
            v.pop(bs, None)
    return out


def sec_timing():
    out = {}
    for p in sorted(glob.glob(os.path.join(RAWT, 'timing', '*.json'))):
        r = json.load(open(p)); tag = os.path.basename(p).split('__')[0]
        tiers = np.asarray(r['tier']); wall = np.asarray(r['wall'], float)
        # the first model update of a run carries a one-off start-up cost (PyTorch initialisation); latencies are
        # medians over the other responses, and that first update is reported separately
        upd = np.where(tiers >= 2)[0]
        keep = np.ones(len(tiers), bool)
        if len(upd):
            keep[upd[0]] = False
        lat = {('t%d' % k): float(np.median(wall[(tiers == k) & keep])) for k in (1, 2, 3) if ((tiers == k) & keep).any()}
        out[tag] = dict(runtime=r['runtime'], adapt_wall=r['wall_total'], n_windows=len(tiers),
                        per_window_ms=1000 * r['runtime'] / max(1, len(tiers)), latency=lat,
                        first_update_s=float(wall[upd[0]]) if len(upd) else None, first_update_tier=int(tiers[upd[0]]) if len(upd) else None,
                        peak_mem_mb=r.get('peak_mem_bytes', 0) / 2 ** 20, mem=r.get('mem'))
    for dev in ['cpu1', 'cpu6', 'gpu']:
        f = os.path.join(RES, 'cost_%s_idle.json' % dev)
        if os.path.exists(f):
            out['cost_%s_idle' % dev] = json.load(open(f))
    return out


def sec_contam():
    """Attack contamination of retrain sets against the attack share of the window (Figure S6)."""
    def pts(R):
        sh, ct = [], []
        for r in R:
            tp, fp, fn, tn = (np.asarray(r[k], float) for k in ('tp', 'fp', 'fn', 'tn'))
            share = (tp + fn) / np.maximum(1, tp + fp + fn + tn)
            c = np.asarray(r['contam'], float); ok = np.isfinite(c) & (np.asarray(r['tier']) >= 2)
            sh += share[ok].tolist(); ct += c[ok].tolist()
        return np.asarray(sh), np.asarray(ct)
    sets = {'cic17_gated_rot0.0': main_runs('cic17', 'gated'),
            'cic17_gated_rot0.5': load(RAW, 'rotation', 'cic17_rot0.5_gated', range(5)),
            'cic17_gated_rot1.0': load(RAW, 'rotation', 'cic17_rot1.0_gated', range(5)),
            'cic17_detect_rot0.0': main_runs('cic17', 'detect'),
            'unsw_gated_rot0.0': main_runs('unsw', 'gated'), 'unsw_detect_rot0.0': main_runs('unsw', 'detect'),
            'ton_gated_rot0.0': main_runs('ton', 'gated'), 'ton_detect_rot0.0': main_runs('ton', 'detect'),
            'cic18_detect_rot0.0': main_runs('cic18', 'detect'),
            'cic18_detect_rot1.0': load(RAW1, 'cic18', 'cic18_rot1.0_detect', range(5))}
    out = {}
    for k, R in sets.items():
        sh, ct = pts(R)
        bins = []
        for lo, hi in [(0, 0.05), (0.05, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]:
            m_ = (sh >= lo) & (sh < hi)
            if m_.any():
                bins.append(dict(lo=lo, hi=min(hi, 1.0), n=int(m_.sum()), contam=float(ct[m_].mean()),
                                 ratio=float(ct[m_].mean() / sh[m_].mean()) if sh[m_].mean() > 0 else 0.0))
        out[k] = dict(n=int(len(ct)), contam_mean=float(ct.mean()) if len(ct) else float('nan'),
                      share_contaminated=float((ct > 0.01).mean()) if len(ct) else float('nan'), bins=bins)
    return out


def sec_perday():
    """Per-day final-verdict F1, recall and FPR on NF-CICIDS2018-v3 (Table S12; the other traces are in Table S2)."""
    out = {}
    for p in POL_MAIN:
        runs = main_runs('cic18', p)
        if not runs:
            continue
        days = sorted(set(runs[0]['window_day']))
        per = {}
        for d in days:
            vals = []
            for r in runs:
                idx = np.where(np.asarray(r['window_day']) == d)[0]
                tp, fp, fn, tn = (float(np.asarray(r[k], float)[idx].sum()) for k in ('tp', 'fp', 'fn', 'tn'))
                vals.append((f1(tp, fp, fn), tp / max(1, tp + fn) if tp + fn > 0 else np.nan, fp / max(1, fp + tn),
                             (tp + fn) / max(1, tp + fp + fn + tn)))
            v = np.asarray(vals)
            per[str(d)] = dict(f1=float(np.nanmean(v[:, 0])), rec=float(np.nanmean(v[:, 1])) if np.isfinite(v[:, 1]).any() else None,
                               fpr=float(np.nanmean(v[:, 2])), att=float(np.nanmean(v[:, 3])))
        out[p] = per
    return out


def sec_data():
    """Test-stream statistics of the four real traces (configuration 0), including how much benign traffic the
    attacking addresses also send (the address-sharing case of the reputation stage)."""
    out = {}
    sys.path.insert(0, HERE)
    from streams import RealStream
    import datetime as _dt
    for tr in TRACES:
        try:
            s = RealStream(tr, 4096, 0)
            n = s.n_windows * 4096; y = s.y[:n]; src = s.src[:n]
            u, c = np.unique(src[y == 1], return_counts=True)
            from_att = np.isin(src, u)
            ben_src = np.setdiff1d(np.unique(src[y == 0]), u)
            wshare = y.reshape(s.n_windows, 4096).mean(1)
            tt = s.t[:n].astype(float)
            if tt.max() > 1e11:                       # milliseconds
                tt = tt / 1000.0
            fmt = lambda x: _dt.datetime.utcfromtimestamp(x).strftime('%Y-%m-%d')
            out[tr] = dict(test_flows=int(n), windows=int(s.n_windows), attack_share=float(y.mean()),
                           attacker_src=int(len(u)), benign_only_src=int(len(ben_src)),
                           benign_src=int(len(np.unique(src[y == 0]))),
                           top1_share=float(c.max() / c.sum()), max_window_share=float(wshare.max()),
                           period=[fmt(tt.min()), fmt(tt.max())],
                           benign_share_of_attacker_flows=float((from_att & (y == 0)).sum() / max(1, from_att.sum())),
                           benign_flows_from_attackers=float((from_att & (y == 0)).sum() / max(1, (y == 0).sum())),
                           days=sorted(set(int(d) for d in s.window_day)))
        except Exception as e:
            out['%s_error' % tr] = repr(e)
    return out

if __name__ == '__main__':
    R = dict(main=sec_main(), paired=sec_paired(), gate=sec_gate(), verify=sec_verify(), ablation=sec_ablation(),
             variants=sec_variants(), synreal=sec_synreal(), timing=sec_timing(), data=sec_data(), contam=sec_contam(), perday=sec_perday(),
             margin=MARGIN)
    tmp = os.path.join(RES, 'results_r1.json.tmp')
    json.dump(R, open(tmp, 'w'), indent=1)
    os.replace(tmp, os.path.join(RES, 'results_r1.json'))
    print({k: len(v) if isinstance(v, dict) else v for k, v in R.items()})
