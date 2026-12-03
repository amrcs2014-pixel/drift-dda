"""v7.1 experiments. Every job uses the frozen v7.0 configuration (experiments.R / experiments.S); runs are
written to results/raw_r1/<exp>/ so the v7.0 logs stay as they were. Run:  python experiments_r1.py <exp>[,<exp>...] [workers]

  dettest     five published jobs re-run with measurement-only logging (must reproduce the stored logs)
  realx       main real-trace runs (UNSW-NB15, CICIDS2017, NF-ToN-IoT-v3) with measurement-only logging
  cic18       NF-CICIDS2018-v3, second held-out trace, frozen configuration (+ address rotation p=1)
  ablation10  ablation on the same 10 configurations as the main results (+ NF-ToN-IoT-v3)
  q99         threshold percentile 99 instead of 95 (configuration and every reset)
  cleancfg    configuration window without the 1% attack admixture
  lscale      blacklist threshold L rescaled to the 1-in-10 sample (L = 200) on the sampled traces
  verify      verification length v in {1, 3, 5} on the real traces
  ae          second detector family: a plain autoencoder behind the same controller
  ext         external label-free adaptive detectors: iForestASD and Half-Space Trees
  synreal     synthetic streams with correlated, heavy-tailed, mixed-type features
  hstfrozen   diagnostic: Half-Space Trees frozen after the configuration window
  oracle      diagnostic (uses labels): the gate fed the inflation of all true-benign flows
"""
import os as _os
_os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('DDA_RAW', os.path.join(HERE, '..', 'results', 'raw_r1'))

from experiments import R, S, job, real_data, syn_data, SEEDS, POL_MAIN, ABLATIONS, DRIFTS
from runner import run_all

REAL3 = ['unsw', 'cic17', 'ton']
X = dict(xlog=True)


def rdata(name, rotation=0.0, **kw):
    d = real_data(name, rotation); d.update(kw); return d


def exp_dettest():
    return [job('dettest', 'cic17_gated', rdata('cic17'), 0, 'gated', R(**X)),
            job('dettest', 'unsw_detect', rdata('unsw'), 0, 'detect', R(**X)),
            job('dettest', 'ton_gated', rdata('ton'), 0, 'gated', R(**X)),
            job('dettest', 'cic17_ssf', rdata('cic17'), 0, 'ssf', R(**X)),
            job('dettest', 'unsw_tier2', rdata('unsw'), 3, 'tier2', R(**X))]


def exp_realx():
    return [job('realx', '%s_%s' % (n, p), rdata(n), s, p, R(**X)) for n in REAL3 for s in SEEDS for p in POL_MAIN]


def exp_cic18():
    J = [job('cic18', 'cic18_%s' % p, rdata('cic18'), s, p, R(**X)) for s in SEEDS for p in POL_MAIN]
    J += [job('cic18', 'cic18_rot1.0_%s' % p, rdata('cic18', 1.0), s, p, R(**X))
          for s in SEEDS[:5] for p in ['static', 'detect', 'tier1', 'tier2', 'gated']]
    return J


def exp_ablation10():
    J = []
    for name in ['unsw', 'cic17', 'ton', 'cic18']:
        for s in (SEEDS[5:] if name in ('unsw', 'cic17') else SEEDS):
            for a, o in ABLATIONS.items():
                J.append(job('ablation10', '%s_%s' % (name, a), rdata(name), s, 'gated', R(), o))
    return J


def exp_q99():
    return [job('q99', '%s_%s' % (n, p), rdata(n), s, p, R(percentile=99, **X))
            for n in REAL3 + ['cic18'] for s in SEEDS for p in ['static', 'tier1', 'tier2', 'detect', 'gated']]


def exp_cleancfg():
    return [job('cleancfg', '%s_%s' % (n, p), rdata(n, config_contam=0.0), s, p, R(**X))
            for n in REAL3 + ['cic18'] for s in SEEDS for p in ['static', 'tier1', 'detect', 'gated']]


def exp_lscale():
    return [job('lscale', '%s_L200_%s' % (n, p), rdata(n), s, p, R(L=200, **X))
            for n in ['ton', 'cic18'] for s in SEEDS for p in ['static', 'tier1', 'detect', 'gated']]


def exp_verify():
    return [job('verify', '%s_v%d' % (n, v), rdata(n), s, 'gated', R(verify_m=v, **X))
            for n in REAL3 + ['cic18'] for v in [1, 3, 5] for s in SEEDS]


def exp_ae():
    A = dict(detector='ae', ae_epochs=30, xlog=True)
    return [job('ae', '%s_%s' % (n, p), rdata(n), s, p, R(**A))
            for n in REAL3 + ['cic18'] for s in SEEDS for p in ['static', 'periodic', 'detect', 'tier1', 'tier2', 'gated']]


def exp_ext():
    J = []
    for n in REAL3 + ['cic18']:
        for s in SEEDS:
            for p in ['iforestasd', 'hst']:
                for rep in [False, True]:
                    J.append(job('ext', '%s_%s%s' % (n, p, '+rep' if rep else ''), rdata(n), s, p, R(),
                                 dict(with_reputation=rep)))
    return J


def exp_hstfrozen():
    """Diagnostic for Section 3.4: Half-Space Trees frozen after the configuration window (three configurations)."""
    return [job('hstfrozen', '%s_hst-frozen' % n, rdata(n), s, 'hst', R(), dict(hst_frozen=True))
            for n in ['cic17', 'ton', 'cic18'] for s in SEEDS[:3]]


def exp_synreal():
    RL = dict(mix=0.5, k=2.5, n_discrete=4, n_binary=2)
    J = []
    for drift in ['none', 'abrupt', 'gradual', 'recurring', 'novel']:
        for rot in [0.0, 1.0]:
            for s in SEEDS:
                for p in ['static', 'periodic', 'detect', 'tier1', 'tier2', 'gated']:
                    J.append(job('synreal', 'hard_%s_rot%.0f_%s' % (drift, rot, p),
                                 syn_data('hard', drift, rot, realism=RL), s, p, S(periodic_k=10)))
    return J


def exp_oracle():
    """Diagnostic (uses labels): the gate fed the inflation of all true-benign flows instead of the trusted proxy."""
    return [job('oracle', '%s_gated-oracle' % n, rdata(n), s, 'gated', R(**X), dict(oracle_severity=True))
            for n in REAL3 + ['cic18'] for s in SEEDS]


EXPS = dict(dettest=exp_dettest, realx=exp_realx, cic18=exp_cic18, ablation10=exp_ablation10, q99=exp_q99,
            cleancfg=exp_cleancfg, lscale=exp_lscale, verify=exp_verify, ae=exp_ae, ext=exp_ext, hstfrozen=exp_hstfrozen, synreal=exp_synreal,
            oracle=exp_oracle)

if __name__ == '__main__':
    names = sys.argv[1].split(',')
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    jobs = []
    for n in names:
        jobs += EXPS[n]()
    run_all(jobs, workers)
