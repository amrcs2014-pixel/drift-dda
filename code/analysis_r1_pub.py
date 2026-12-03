"""v7.1 analyses that need only the v7.0 run logs (results/raw):
 (a) when does reputation stop protecting the retrain sets? Attack contamination of each retrain set
     against the attack share of its window, under address rotation p in {0, 0.5, 1}, UNSW-NB15 and CICIDS2017.
 (b) what did the gate do during the slow-poisoning campaign (an attacker shifting traffic slowly)?
Writes results/results_r1_pub.json."""
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
RAW = os.path.join(RES, 'raw')


def load(exp, pat):
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(RAW, exp, pat)))]


def contamination_vs_share():
    out = {}
    bins = [0, 0.05, 0.2, 0.4, 0.6, 0.8, 1.01]
    for tr in ['unsw', 'cic17']:
        for rot, exp, pat in [(0.0, 'real', '%s_gated__s*.json'), (0.5, 'rotation', '%s_rot0.5_gated__s*.json'),
                              (1.0, 'rotation', '%s_rot1.0_gated__s*.json')]:
            runs = load(exp, pat % tr)
            sh, ct = [], []
            for r in runs:
                tp, fp, fn, tn = (np.asarray(r[k], float) for k in ('tp', 'fp', 'fn', 'tn'))
                share = (tp + fn) / np.maximum(1, tp + fp + fn + tn)
                c = np.asarray(r['contam'], float)
                ok = np.isfinite(c) & (np.asarray(r['tier']) >= 2)          # windows with a retrain set (Tiers 2-3)
                sh += share[ok].tolist(); ct += c[ok].tolist()
            sh, ct = np.asarray(sh), np.asarray(ct)
            rows = []
            for lo, hi in zip(bins[:-1], bins[1:]):
                m = (sh >= lo) & (sh < hi)
                if m.any():
                    rows.append(dict(lo=lo, hi=min(hi, 1.0), n=int(m.sum()), contam_mean=float(ct[m].mean()),
                                     contam_max=float(ct[m].max())))
            out['%s_rot%.1f' % (tr, rot)] = dict(n_updates=int(len(ct)), runs=len(runs), by_share=rows,
                                                 contam_mean=float(ct.mean()) if len(ct) else float('nan'))
    return out


def poison_gate():
    out = {}
    for pois in ['clean', 'pois']:
        for pol in ['gated', 'tier1', 'detect']:
            runs = load('poison', '%s_%s__s*.json' % (pois, pol))
            if not runs:
                continue
            T = np.array([[int((np.asarray(r['tier'])[30:90] == k).sum()) for k in (1, 2, 3)] for r in runs])
            tau_growth = [r['tau'][89] / r['tau'][29] for r in runs if len(r['tau']) > 89 and r['tau'][29] > 0]
            sev = [np.nanmax(np.asarray(r['sev'], float)[30:90]) if np.isfinite(np.asarray(r['sev'], float)[30:90]).any()
                   else np.nan for r in runs]
            out['%s_%s' % (pois, pol)] = dict(tiers_campaign=T.mean(0).tolist(), tau_growth=float(np.mean(tau_growth)),
                                              max_sev_campaign=float(np.nanmean(sev)), n=len(runs))
    return out


if __name__ == '__main__':
    R = dict(contamination=contamination_vs_share(), poison_gate=poison_gate())
    json.dump(R, open(os.path.join(RES, 'results_r1_pub.json'), 'w'), indent=1)
    for k, v in R['contamination'].items():
        print(k, 'updates', v['n_updates'], 'mean contam %.3f' % v['contam_mean'],
              ' | '.join('%.2f-%.2f: %.3f (n=%d)' % (b['lo'], b['hi'], b['contam_mean'], b['n']) for b in v['by_share']))
    for k, v in R['poison_gate'].items():
        print(k, v)
