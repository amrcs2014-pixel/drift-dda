# DRIFT-DDA

Code and aggregated results for DRIFT-DDA, a severity-gated, reputation-aware adaptation controller for
unsupervised network intrusion detection under natural traffic drift (Amr H. Abdelhaliem, Irbid National
University).

DRIFT-DDA is a label-free adaptation controller for an unsupervised f-AnoGAN network intrusion detector with
per-address IP reputation (GAN-DDA dictionaries). When a Page–Hinkley monitor raises a drift alarm, it
measures how far the score percentile of reputation-trusted traffic has inflated and picks the cheapest
response that should suffice: reset the alarm threshold, fine-tune the encoder, or warm re-fit the whole
model. It escalates when an update does not restore the fit. Thresholds and retrain sets are estimated on
trusted traffic. A majority-evidence blacklist and a volume-surge quarantine keep drifted benign hosts and
suddenly dominant sources from corrupting reputation and adaptation.

![Architecture](results/figures/fig1_architecture.png)

## Versions

- **v7.0**: the original experiments; every number is in `results/results_v7.json` and the per-run logs are
  attached to the v7.0 release.
- **v7.1**: further experiments on the same frozen configuration; every number is in `results/results_r1.json`
  (and `results/results_r1_pub.json` for analyses that read only the v7.0 logs), and the per-run logs are
  attached to the v7.1 release. v7.1 adds options to `core.py`, `streams.py`, `runner.py` and `prep_real.py`;
  v7.0 jobs re-run with the v7.1 code reproduce the v7.0 logs bit for bit (`check_determinism.py`).

## What the evaluation covers

- **Real traces in timestamp order with their real IP addresses**: UNSW-NB15 full records, the corrected
  CICIDS2017 (Engelen et al.), and NF-ToN-IoT-v3, which was held out from all design and tuning (1-in-10
  systematic sample).
- **Attacker address rotation** on every real trace (a share *p* of attack flows moved to never-seen addresses).
- **Controlled synthetic streams**: easy and hard attacks; abrupt, gradual, recurring and novel-attack drift;
  a no-drift control; a severity sweep.
- **Baselines** sharing the identical pipeline: static, periodic, Tier-1-only, Tier-2-only, Tier-3-only
  (drift-triggered full retraining), and a label-free SSF-style policy (supplementary only).
- **Analyses**: ablations, injected-shift retrain-set composition, slow poisoning, a quality–cost frontier,
  one-at-a-time sensitivity, and wall-clock cost per tier against model width.
- **Tuning**: the gate parameters (λ, ρ2, ρ3) were tuned once on held-out synthetic seeds 100–104 with a
  pre-stated rule, then frozen for every test stream (`results/tuning_selected.json`).

Added in v7.1, all with the frozen v7.0 configuration:

- **A second held-out trace**, NF-CICIDS2018-v3 (1-in-10 systematic sample), whose configuration rule was fixed
  from the trace profile before any detector was run, with and without full address rotation.
- **External label-free adaptive detectors** on the same streams, windows and metrics: iForestASD and
  Half-Space Trees (river), each on its own and with the reputation stage.
- **A second detector family**: a plain autoencoder behind the same controller.
- **Robustness of the frozen design**: threshold percentile 99, a configuration window without attacks, the
  blacklist threshold rescaled to the sampled traces, verification length 1, 3 and 5, and the ablation on all
  ten configurations.
- **Synthetic streams with correlated, heavy-tailed, mixed-type features.**
- **Label-using diagnostics** (never inputs to any policy): the gate statistic on all true-benign flows, and
  Half-Space Trees frozen after configuration.
- **Run time and memory** of every policy on every real trace (one fresh process per run, CPU only, on an
  otherwise idle machine), and the per-tier cost against model width measured again on an idle machine.

The v7.0 tables and figures (`results/tables/`, `results/figures/`) are generated from `results/results_v7.json`;
the v7.1 figures (`figures_r1.py`) from `results/results_r1.json`.

## Repository layout

```
code/                 detector, controller, streams, experiments, runner, aggregation, tables, figures
  core.py             f-AnoGAN, GAN-DDA dictionaries (+ majority blacklist), surge quarantine, DMAC, run_stream
  streams.py          synthetic family, real traces (timestamp order, real addresses, rotation), injected shift
  config.py           frozen v7 design and model/dictionary parameters
  prep_real.py        one-time caches of the three real traces
  tune.py             held-out tuning of (lambda, rho2, rho3)
  experiments.py      every experiment in the paper (+ the post-hoc variants, reported separately)
  runner.py           resumable multiprocessing runner; one JSON log per run
  metrics.py, aggregate.py, make_tables.py, figures.py, data_table.py, cost_bench.py
  ext_baselines.py    (v7.1) iForestASD and Half-Space Trees on the same streams, windows and metrics
  experiments_r1.py   (v7.1) every v7.1 experiment; one JSON log per run in results/raw_r1/
  check_determinism.py  (v7.1) compares re-runs with the v7.0 logs field by field
  timing_r1.py        (v7.1) run time and peak memory per policy and trace, one fresh process per run (Windows)
  analysis_r1.py      (v7.1) paired comparisons, equivalence tests, timing -> results/results_r1.json
  analysis_r1_pub.py  (v7.1) analyses of the v7.0 logs -> results/results_r1_pub.json
  figures_r1.py       (v7.1) figures -> results/figures_r1/
  tools/              author's queue/packaging helpers (Windows scheduled task, LaTeX packaging)
  design_phase/       pilots and diagnostics used while designing v7 (kept for transparency)
results/
  results_v7.json     every aggregated number (means, 95% CIs, per-configuration values, paired tests)
  tuning_selected.json, data_table.json, cost_*.json, diag_ton.json, heldout_first_run_with_identifier.json
  results_r1.json, results_r1_pub.json   (v7.1) every v7.1 number
  cost_*_idle.json    (v7.1) per-tier cost against model width, measured on an idle machine
  tables/, figures/   generated LaTeX tables, numbers.tex macros, figures (PDF + PNG)
```

The per-run logs (one JSON per run) are attached to the GitHub releases:

- v7.0: `DRIFT_DDA_v7_run_logs.zip` (5,287 runs, 176 MB unpacked); unpack into `results/raw/`.
- v7.1: `DRIFT_DDA_v7.1_run_logs.zip` (2,319 runs, 252 MB unpacked); unpack into `results/` (it creates
  `results/raw_r1/` and `results/raw_r1_timing/`). The v7.1 analyses also read the v7.0 logs.

## Data

The traces are public; download them from their providers and point the environment variables at them.

| Trace | Provider | Variable (default under `data/raw/`) |
|---|---|---|
| UNSW-NB15 full records with `srcip`/`dstip`/`Stime` (parquet) | UNSW Canberra | `DDA_UNSW_DIR` |
| CICIDS2017, corrected release (`monday.csv` … `friday.csv`) | Engelen et al., imec-DistriNet | `DDA_CIC_DIR` |
| NF-ToN-IoT-v3 (`NF-ToN-IoT-v3.zip`) | University of Queensland NetFlow v3 datasets | `DDA_TON_ZIP` |
| NF-CICIDS2018-v3 (`NF-CICIDS2018-v3.zip`), v7.1 | University of Queensland NetFlow v3 datasets | `DDA_CIC18_ZIP` |

Addresses, ports, timestamps and connection identifiers (TCP initial sequence numbers, DNS transaction IDs)
are never model inputs.

## Reproduce

Tested with Python 3.11.9 on Windows 11, CPU only (one thread per run).

```bash
pip install -r requirements.txt
cd code
python prep_real.py unsw cic ton          # one-time caches in ../data/
python tune.py run 4                      # held-out tuning -> ../results/tuning_selected.json
python experiments.py real,heldout,rotation,synth,ablation,injected,poison,severity,frontier,sensitivity,posthoc 4
python cost_bench.py --device cpu --threads 1 --out ../results/cost_cpu1.json
python aggregate.py && python make_tables.py && python figures.py
```

The full set of runs took about 9 hours of wall-clock time with 4–6 parallel workers on a 6-core CPU. Every run writes `results/raw/<experiment>/<tag>__s<seed>.json`
and is skipped if that file exists, so interrupted runs resume where they stopped. To regenerate only the
tables and figures from the released results, run `python make_tables.py && python figures.py`; Figure 2
also needs the run logs.

### v7.1

```bash
cd code
python prep_real.py cic18                 # one-time cache of NF-CICIDS2018-v3
python experiments_r1.py dettest,realx,cic18,ablation10,ext,hstfrozen,ae,q99,cleancfg,verify,lscale,synreal,oracle 4
python check_determinism.py dettest       # re-runs against the v7.0 logs: must report "differing: 0"
python timing_r1.py                       # Windows only; run alone on an otherwise idle machine
python cost_bench.py --device cpu --threads 1 --out ../results/cost_cpu1_idle.json
python cost_bench.py --device cpu --threads 6 --out ../results/cost_cpu6_idle.json
python cost_bench.py --device cuda --threads 1 --out ../results/cost_gpu_idle.json
python analysis_r1_pub.py && python analysis_r1.py && python figures_r1.py
```

Runs are resumable in the same way (`results/raw_r1/<experiment>/<tag>__s<seed>.json`). `timing_r1.py`
reads the peak working set through the Windows API, so it runs on Windows only; no other script makes
Windows-specific calls.

### Edge-device cost

`cost_bench.py` runs unchanged on a Raspberry Pi 4/5 with 64-bit OS
(`pip install torch numpy scipy scikit-learn pandas`):

```bash
python cost_bench.py --device cpu --threads 4 --out ../results/cost_pi4t.json
```

## License

MIT; see `LICENSE`.
