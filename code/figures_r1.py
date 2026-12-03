"""Figures for v7.1 (same palette and style as figures.py). Output: results/figures_r1/ (or $DDA_FIGS_DIR)
  fig2_real_timelines_r1   timelines on the four real traces (NF-CICIDS2018-v3 added)
  fig3_rotation_r1         address rotation (NF-CICIDS2018-v3 added)
  fig5_gate_validity       threshold inflation on the trusted proxy vs. on all true-benign flows
  figS6_contamination      retrain-set contamination against the attack share of the window
  figS7_synreal            post-drift Stage-I F1 on the heavy-tailed, mixed-type synthetic streams"""
import json, os, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import figures as F                                   # palette, labels, rc settings
from metrics import window_fpr

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
OUT = os.environ.get('DDA_FIGS_DIR', os.path.join(HERE, '..', 'results', 'figures_r1'))
os.makedirs(OUT, exist_ok=True)
NAME = {'unsw': 'UNSW-NB15', 'cic17': 'CICIDS2017', 'ton': 'NF-ToN-IoT-v3 (held out)', 'cic18': 'NF-CICIDS2018-v3 (held out)'}


def runs(root, exp, tag, seeds=range(10)):
    out = []
    for s in seeds:
        p = os.path.join(RES, root, exp, '%s__s%d.json' % (tag, s))
        if os.path.exists(p):
            out.append(json.load(open(p)))
    return out


def main_runs(tr, p):
    return runs('raw_r1', 'cic18', 'cic18_%s' % p) if tr == 'cic18' else runs('raw_r1', 'realx', '%s_%s' % (tr, p))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(OUT, name + '.pdf'), bbox_inches='tight')
    plt.close(fig); print('wrote', name)


def f1(tp, fp, fn):
    return 2 * tp / max(1, 2 * tp + fp + fn)


def fig_timelines():
    trs = [t for t in ['unsw', 'cic17', 'ton', 'cic18'] if main_runs(t, 'static')]
    fig, axes = plt.subplots(2, len(trs), figsize=(3.1 * len(trs), 4.4), squeeze=False)
    for j, tr in enumerate(trs):
        dps = []
        for p in ['static', 'tier1', 'detect', 'gated']:
            R = main_runs(tr, p)
            if not R:
                continue
            fpr = np.nanmean([window_fpr(r) for r in R], 0)
            rec = np.nanmean([np.where(np.asarray(r['tp'], float) + np.asarray(r['fn'], float) >= 50,
                                       np.asarray(r['tp'], float) / np.maximum(1, np.asarray(r['tp'], float) + np.asarray(r['fn'], float)),
                                       np.nan) for r in R], 0)
            x = np.arange(len(fpr))
            axes[0, j].plot(x, F.roll(fpr), color=F.COL[p], ls=F.LS[p], label=F.SHORT[p], lw=1.4 if p != 'gated' else 1.9)
            axes[1, j].plot(x, F.roll(rec), color=F.COL[p], ls=F.LS[p], lw=1.4 if p != 'gated' else 1.9)
            dps = R[0].get('drift_points', [])
        for a in axes[:, j]:
            for d in dps:
                a.axvline(d, color=F.INK2, lw=0.8, ls='--')
        axes[0, j].set_title(NAME[tr], fontsize=9, color=F.INK)
        axes[0, j].set_ylim(0, 1); axes[1, j].set_ylim(0, 1.02)
        axes[1, j].set_xlabel('window (4096 flows, time order)')
    axes[0, 0].set_ylabel('false-positive rate\n(5-window mean)'); axes[1, 0].set_ylabel('recall\n(windows with ≥50 attacks)')
    axes[0, 0].legend(ncol=2, fontsize=7.5, loc='upper left')
    fig.tight_layout(); save(fig, 'fig2_real_timelines_r1')


def fig_rotation():
    pols = ['static', 'detect', 'tier1', 'tier2', 'gated']
    trs = ['unsw', 'cic17', 'ton', 'cic18']
    fig, axes = plt.subplots(1, 4, figsize=(12.4, 2.9), squeeze=False)
    for j, tr in enumerate(trs):
        a = axes[0, j]
        for p in pols + ['gated-norep', 'gated-fresh']:
            xs, ys, es = [], [], []
            for rot in [0.0, 0.5, 1.0]:
                if p == 'gated-norep':
                    R = runs('raw', 'rotation', '%s_rot%.1f_gated-norep' % (tr, rot), range(5)) if rot > 0 and tr in ('unsw', 'cic17') else []
                elif p == 'gated-fresh':
                    R = runs('raw', 'posthoc', '%s_rot%.1f_gated-fresh' % (tr, rot), range(5)) if tr != 'cic18' else []
                elif rot == 0:
                    R = main_runs(tr, p)
                elif tr in ('unsw', 'cic17'):
                    R = runs('raw', 'rotation', '%s_rot%.1f_%s' % (tr, rot, p), range(5))
                elif tr == 'ton':
                    R = runs('raw', 'heldout', 'ton_rot%.1f_%s' % (rot, p), range(5))
                else:
                    R = runs('raw_r1', 'cic18', 'cic18_rot%.1f_%s' % (rot, p), range(5))
                if R:
                    v = [f1(sum(r['tp']), sum(r['fp']), sum(r['fn'])) for r in R]
                    xs.append(rot); ys.append(np.mean(v)); es.append(1.96 * np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0)
            if not xs:
                continue
            if p == 'gated-norep':
                a.errorbar(xs, ys, yerr=es, color=F.COL['gated'], marker='x', ls=':', lw=1.1, label='DRIFT-DDA w/o reputation', ms=5, capsize=2)
            elif p == 'gated-fresh':
                a.errorbar(xs, ys, yerr=es, color=F.COL['gated'], marker='o', mfc='white', ls='--', lw=1.1,
                           label='DRIFT-DDA + fresh-source guard (post hoc)', ms=5, capsize=2)
            else:
                a.errorbar(xs, ys, yerr=es, color=F.COL[p], marker=F.MK[p], ls=F.LS[p], label=F.SHORT[p], ms=5, capsize=2)
        a.set_title(NAME[tr], fontsize=9); a.set_xlabel('share of attack flows from fresh addresses'); a.set_ylim(0, 1)
        a.set_xticks([0, 0.5, 1.0])
    axes[0, 0].set_ylabel('final F1 (whole test stream)')
    h, l = [], []
    for a in axes[0]:
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, ncol=4, fontsize=7, loc='lower center', bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(rect=(0, 0.1, 1, 1)); save(fig, 'fig3_rotation_r1')


def fig_gate():
    trs = [t for t in ['unsw', 'cic17', 'ton', 'cic18'] if any('sig_true' in r for r in main_runs(t, 'gated'))]
    fig, axes = plt.subplots(2, len(trs), figsize=(3.1 * len(trs), 5.0), squeeze=False)
    tcol = {1: '#1baf7a', 2: '#eda100', 3: '#eb6834'}
    for j, tr in enumerate(trs):
        G = [r for r in main_runs(tr, 'gated') if 'sig_true' in r]
        S = [r for r in main_runs(tr, 'static') if 'sig_true' in r]
        a = axes[0, j]
        if S:
            st = np.nanmedian([np.asarray(r['sig_true'], float) for r in S], 0)
            a.plot(F.roll(st), color=F.COL['static'], lw=1.0, ls=':', label='static: all true-benign flows')
        sp = np.nanmedian([np.asarray(r['sig_proxy'], float) for r in G], 0)
        sg = np.nanmedian([np.asarray(r['sig_true'], float) for r in G], 0)
        a.plot(F.roll(sg), color='#52514e', lw=1.3, label='DRIFT-DDA: all true-benign flows')
        a.plot(F.roll(sp), color=F.COL['gated'], lw=1.6, label='DRIFT-DDA: trusted proxy (gate input)')
        for y, lab in ((1.5, 'ρ2'), (3.0, 'ρ3')):
            a.axhline(y, color=F.INK2, lw=0.7, ls='--')
        a.set_yscale('log'); a.set_title(NAME[tr], fontsize=9); a.set_xlabel('window')
        b = axes[1, j]
        xs, ys, cs = [], [], []
        for r in G:
            al = np.asarray(r['alarm']) > 0
            p = np.asarray(r['sig_proxy'], float); t_ = np.asarray(r['sig_true'], float)
            m = al & np.isfinite(p) & np.isfinite(t_)
            xs += t_[m].tolist(); ys += p[m].tolist()
            cs += [tcol[1 if v < 1.5 else (2 if v < 3 else 3)] for v in t_[m]]
        if xs:
            b.scatter(xs, ys, c=cs, s=10, alpha=0.75, edgecolors='none')
            lo, hi = min(xs + ys) * 0.8, max(xs + ys) * 1.25
            b.plot([lo, hi], [lo, hi], color=F.INK2, lw=0.8)
            for v in (1.5, 3.0):
                b.axhline(v, color=F.INK2, lw=0.6, ls='--'); b.axvline(v, color=F.INK2, lw=0.6, ls='--')
            b.set_xscale('log'); b.set_yscale('log')
        b.set_xlabel('inflation on all true-benign flows'); b.set_title('at drift alarms (10 configurations)', fontsize=8)
    axes[0, 0].set_ylabel('threshold inflation σ (5-window median)'); axes[1, 0].set_ylabel('inflation on trusted proxy (gate)')
    from matplotlib.lines import Line2D
    h, l = axes[0, 0].get_legend_handles_labels()
    h += [Line2D([], [], marker='o', ls='', color=tcol[k], ms=5) for k in (1, 2, 3)]
    l += ['alarm: true inflation < ρ2 (Tier 1)', 'ρ2 ≤ true inflation < ρ3 (Tier 2)', 'true inflation ≥ ρ3 (Tier 3)']
    fig.legend(h, l, ncol=3, fontsize=7, loc='lower center', bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1)); save(fig, 'fig5_gate_validity')


def contamination_points(R):
    """(attack share of the window, contamination of its retrain set) for every Tier-2/3 update of DRIFT-DDA."""
    sh, ct = [], []
    for r in R:
        tp, fp, fn, tn = (np.asarray(r[k], float) for k in ('tp', 'fp', 'fn', 'tn'))
        share = (tp + fn) / np.maximum(1, tp + fp + fn + tn)
        c = np.asarray(r['contam'], float); ok = np.isfinite(c) & (np.asarray(r['tier']) >= 2)
        sh += share[ok].tolist(); ct += c[ok].tolist()
    return np.asarray(sh), np.asarray(ct)


def fig_contamination():
    sets = [('cic17', [(0.0, main_runs('cic17', 'gated')),
                       (0.5, runs('raw', 'rotation', 'cic17_rot0.5_gated', range(5))),
                       (1.0, runs('raw', 'rotation', 'cic17_rot1.0_gated', range(5)))]),
            # DRIFT-DDA never built a retrain set on NF-CICIDS2018-v3 (every alarm was a threshold reset); Tier-3-only
            # draws its retrain sets with the same rule
            ('cic18', [(0.0, main_runs('cic18', 'detect')), (1.0, runs('raw_r1', 'cic18', 'cic18_rot1.0_detect', range(5)))])]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
    for a, (tr, rr) in zip(axes, sets):
        for rot, R in rr:
            sh, ct = contamination_points(R)
            mk = {0.0: 'o', 0.5: 's', 1.0: '^'}[rot]
            a.scatter(sh, ct, marker=mk, s=16, alpha=0.7, label='p = %.1f (%d updates)' % (rot, len(sh)),
                      color={0.0: F.COL['gated'], 0.5: '#eda100', 1.0: '#eb6834'}[rot])
        a.plot([0, 1], [0, 1], color=F.INK2, lw=0.6, ls='--')
        a.set_title(NAME[tr] + (' — DRIFT-DDA' if tr == 'cic17' else ' — Tier-3-only'), fontsize=9)
        a.set_xlabel('attack share of the adaptation window'); a.set_xlim(-0.02, 1); a.set_ylim(-0.02, 1)
        a.legend(fontsize=6.5, loc='upper left')
    axes[0].set_ylabel('attack contamination of the retrain set')
    fig.tight_layout(); save(fig, 'figS6_contamination')


def fig_synreal():
    R = json.load(open(os.path.join(RES, 'results_r1.json')))['synreal']
    pols = ['static', 'periodic', 'detect', 'tier1', 'tier2', 'gated']
    scen = [(d, r) for d in ['none', 'abrupt', 'gradual', 'recurring', 'novel'] for r in (0, 1)]
    scen = [s for s in scen if 'hard_%s_rot%d_gated' % s in R]
    if not scen:
        return
    for metric, name, ttl in [('post_f1_s1', 'figS7_synreal', 'post-drift Stage-I F1, heavy-tailed mixed-type streams')]:
        Mx = np.array([[R.get('hard_%s_rot%d_%s' % (d, r, p), {}).get(metric, {}).get('mean', np.nan) for p in pols] for d, r in scen])
        D = np.nanmax(Mx, 1, keepdims=True) - Mx
        fig, ax = plt.subplots(figsize=(5.6, 0.32 * len(scen) + 1.2))
        im = ax.imshow(D, cmap='Blues', vmin=0, vmax=max(0.2, np.nanmax(D)), aspect='auto')
        for i in range(len(scen)):
            for jj in range(len(pols)):
                if np.isfinite(Mx[i, jj]):
                    ax.text(jj, i, '%.2f' % Mx[i, jj], ha='center', va='center', fontsize=6.5, color='white' if D[i, jj] > 0.12 else F.INK)
        ax.set_xticks(range(len(pols))); ax.set_xticklabels([F.SHORT[p] for p in pols], fontsize=7.5)
        ax.set_yticks(range(len(scen))); ax.set_yticklabels(['hard %s, %s IPs' % (d, 'rotating' if r else 'fixed') for d, r in scen], fontsize=7)
        ax.grid(False); cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label('gap to best policy in row', fontsize=7.5)
        ax.set_title(ttl, fontsize=9); fig.tight_layout(); save(fig, name)


def fig_cost():
    """Figure 7 re-measured on an otherwise idle machine."""
    C = {}
    for dev in ['cpu1', 'cpu6', 'gpu']:
        f = os.path.join(RES, 'cost_%s_idle.json' % dev)
        if os.path.exists(f):
            C[dev] = json.load(open(f))
    if not C:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    style = {'cpu1': ('1 CPU thread', '-'), 'cpu6': ('6 CPU threads', '--'), 'gpu': ('GPU (GTX 1060)', ':')}
    for dev, res in C.items():
        rows = res['rows']; wds = [r['width'] for r in rows]
        lab, ls = style[dev]
        for tier, col, mk in [('tier2_s', '#eda100', 'D'), ('tier3_s', '#eb6834', 's')]:
            axes[0].plot(wds, [r[tier] for r in rows], color=col, ls=ls, marker=mk, ms=4,
                         label='%s, %s' % ('Tier 2' if tier == 'tier2_s' else 'Tier 3', lab))
        axes[1].plot(wds, [r['tier3_s'] * 1e4 for r in rows], color='#eb6834', ls=ls, marker='s', ms=4, label=lab)
    axes[0].set_xscale('log', base=2); axes[0].set_yscale('log'); axes[0].set_xlabel('hidden width')
    axes[0].set_ylabel('wall-clock per update (s)')
    axes[1].set_xscale('log', base=2); axes[1].set_yscale('log'); axes[1].set_xlabel('hidden width')
    axes[1].set_ylabel('flows judged by the stale model\nduring one Tier-3 update (10,000 flows/s)')
    lo, hi = axes[0].get_ylim(); axes[0].set_ylim(lo, hi * 30)          # room for the legend above the curves
    axes[0].legend(fontsize=6, ncol=2, loc='upper left', frameon=False); axes[1].legend(fontsize=6.5)
    fig.tight_layout(); save(fig, 'fig7_cost_idle')


def fig_ablation():
    """Figure S4 redrawn: synthetic panels from the v7.0 results, real traces from ten configurations."""
    R1 = json.load(open(os.path.join(RES, 'results_r1.json')))['ablation']
    tab = F.R.get('ablation', {})
    order = F.ABL_ORDER
    lab = dict(F.ABL_LABEL, rule_base='no widening (score-only retrain set)', tau_v6='score-truncated threshold reset',
               severity_v6='anomaly-rate severity', v6controller='initial controller (all initial rules)',
               **{'v6controller-detect': 'Tier-3 only, monitor never reset'})
    sets = ['hard_abrupt_rot1', 'hard_recurring_rot1', 'unsw', 'cic17', 'ton', 'cic18']
    title = {'hard_abrupt_rot1': 'syn. hard abrupt, rot.', 'hard_recurring_rot1': 'syn. hard recurring, rot.',
             'unsw': 'UNSW-NB15', 'cic17': 'CICIDS2017', 'ton': 'NF-ToN-IoT-v3', 'cic18': 'NF-CICIDS2018-v3'}
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 7.4), sharey=True)
    for j, s in enumerate(sets):
        a = axes.flat[j]; vals = []
        for v in order:
            if s.startswith('hard'):
                mu, e = F.m(tab.get('%s_%s' % (s, v), {}), 'post.f1')
            else:
                x = R1.get('%s_%s' % (s, v))
                if x:
                    mu, e = x['f1']['mean'], x['f1']['ci']
                elif v == 'v6controller' and s in ('unsw', 'cic17'):
                    mu, e = F.m(tab.get('%s_%s' % (s, v), {}), 'all.f1')
                else:
                    mu, e = np.nan, np.nan
            vals.append((lab[v], mu, e))
        y = np.arange(len(vals))
        a.barh(y, [0 if not np.isfinite(v[1]) else v[1] for v in vals], xerr=[0 if not np.isfinite(v[2]) else v[2] for v in vals],
               color=['#2a78d6' if i == 0 else '#9db9de' for i in range(len(vals))],
               error_kw=dict(lw=0.8, capsize=1.5, ecolor=F.INK2), height=0.7)
        for yi, v in zip(y, vals):
            if not np.isfinite(v[1]):
                a.text(0.02, yi, 'not run', va='center', fontsize=6, color=F.INK2)
        a.axvline(vals[0][1], color='#2a78d6', lw=0.8, ls='--')
        a.set_yticks(y); a.set_yticklabels([v[0] for v in vals], fontsize=7); a.invert_yaxis(); a.set_xlim(0, 1)
        a.set_title(title[s], fontsize=8.5)
        a.set_xlabel('post-drift $F_1$' if s.startswith('hard') else 'final $F_1$ (whole stream)')
    fig.tight_layout(); save(fig, 'figS4_ablation_r1')


if __name__ == '__main__':
    import sys
    todo = sys.argv[1:] or ['timelines', 'rotation', 'gate', 'contamination', 'synreal', 'cost', 'ablation']
    for t in todo:
        try:
            globals()['fig_' + t]()
        except Exception as e:
            import traceback; traceback.print_exc(); print('FAILED', t, e)
