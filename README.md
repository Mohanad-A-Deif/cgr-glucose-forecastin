# CGR: Complexity-Gated Reversion forecaster for continuous glucose monitoring

Code and results for the manuscript

> **Do Entropy and Fractal Descriptors Improve Glucose Forecasting? A Placebo-Controlled Evaluation and a Complexity-Gated Closed-Form Forecaster**

Repository: https://github.com/Mohanad-A-Deif/cgr-glucose-forecastin

The repository contains everything needed to reproduce the tables and figures of the paper: a dependency-light re-implementation of the GlucoBench evaluation protocol, the CGR forecaster, all evaluated variants (level terms, volatility gates, entropy and fractal gates, graph diffusion, placebo gates), and the result files produced by the runs reported in the paper.

## What is here

| Path | Content |
|---|---|
| `gb.py` | GlucoBench data protocol (interpolation, segmenting, seeded splits, back-test windows) without `darts` / `torch` |
| `model.py` | Feature construction for CGR and all variants; closed-form ridge solver |
| `diffusion.py` | Complexity descriptors and the multi-scale graph heat-diffusion operator (evaluated alternative) |
| `bench.py` | Benchmark run, seeds 10-19, in-distribution and out-of-distribution test sets |
| `exp_paper.py` | Component ablation, patient-level cross-validation statistics, clinical metrics, timing, training-size analysis |
| `collect.py`, `mk_tables.py`, `figs.py` | Assemble published comparator results, write LaTeX tables, draw figures |
| `repro.py` | Protocol check: re-estimates the benchmark's linear model |
| `run_all.py` | Runs every step in order |
| `dev/` | Scripts used during model development on the two development datasets |
| `results/` | Result files (CSV / JSON) behind every number in the paper |
| `tables/`, `figures/` | LaTeX table bodies and figures generated from `results/` |

## Requirements

Python 3.9 or later, CPU only.

```
git clone https://github.com/Mohanad-A-Deif/cgr-glucose-forecastin.git
cd cgr-glucose-forecastin
pip install -r requirements.txt
```

## Data

The five datasets (Broll, Colas, Dubosson, Hall, Weinstock) are those curated by GlucoBench (Sergazinov et al., ICLR 2024). They are not redistributed here because each keeps its own licence. Fetch them, together with the benchmark's published result logs, with:

```
python get_data.py
```

This clones https://github.com/IrinaStatsLab/GlucoBench into `./GlucoBench` and unpacks `raw_data.zip`. To use an existing clone, set the environment variable `GLUCOBENCH_DIR`.

## Reproducing the paper

```
python run_all.py
```

or step by step:

```
python repro.py colas                 # protocol check against the published linear model
python bench.py iglu colas dubosson hall weinstock
python exp_paper.py ablate   <dataset>
python exp_paper.py cvstats  <dataset>
python exp_paper.py clinical <dataset>
python exp_paper.py timing   <dataset>
python exp_paper.py subjcurve colas
python exp_paper.py subjcurve weinstock
python collect.py && python mk_tables.py && python figs.py
```

The dataset key `iglu` is the Broll dataset. A full run takes roughly 30 to 40 minutes on two CPU cores; the Weinstock ablation is the longest step. The estimator is deterministic for a given split, so `results/` and `tables/` are regenerated exactly, except for wall-clock timings.

## Main results

Mean squared error in (mg/dL)^2 under the GlucoBench protocol (12-step, one-hour horizon; mean over ten seeds). "Linear" is the glucose-only linear model re-estimated on identical splits.

| Dataset | Split | Linear | CGR | Change | Seeds won |
|---|---|---|---|---|---|
| Broll | ID | 377.65 | 345.03 | +8.6% | 10/10 |
| Broll | OOD | 440.88 | 417.21 | +5.4% | 10/10 |
| Colas | ID | 95.05 | 89.93 | +5.4% | 10/10 |
| Colas | OOD | 89.90 | 85.45 | +5.0% | 10/10 |
| Dubosson | ID | 613.14 | 677.84 | -10.6% | 0/10 |
| Dubosson | OOD | 689.08 | 758.86 | -10.1% | 0/10 |
| Hall | ID | 203.23 | 201.25 | +1.0% | 10/10 |
| Hall | OOD | 175.38 | 167.50 | +4.5% | 10/10 |
| Weinstock | ID | 624.76 | 585.84 | +6.2% | 10/10 |
| Weinstock | OOD | 738.26 | 698.94 | +5.3% | 10/10 |

Notes for readers:

- Colas and Hall were used for model development; Broll, Dubosson, and Weinstock were held out and run once with the frozen configuration.
- CGR is worse than the linear model on Dubosson, the smallest dataset. The training-size analysis (`results/subjcurve_*.csv`) places the break-even point near 6,000 training windows.
- Comparator results for ARIMA, Linear, XGBoost, Transformer, NHiTS, TFT, Gluformer, and Latent ODE in `results/benchmark_table.csv` are taken from the result logs distributed with GlucoBench. Those models were not re-run here.

## Result files

| File | Content |
|---|---|
| `results/bench_<dataset>.json` | Per-seed MSE / MAE of CGR, the re-estimated linear model, and persistence |
| `results/benchmark_table.csv` | All models, all datasets, ID and OOD |
| `results/ablation_<dataset>.csv` | Per-seed benchmark results of every model variant |
| `results/cv_stats_<dataset>.csv`, `results/cv_perpatient_<dataset>.csv` | Patient-level cross-validation: summary statistics and per-subject MSE |
| `results/clinical_<dataset>.csv` | RMSE by lead time, Clarke error grid zones, hypo- and hyperglycemia detection |
| `results/timing_<dataset>.json` | Fitting and inference time |
| `results/subjcurve_<dataset>.csv`, `results/learncurve_<dataset>.csv` | Training-size analyses (by subjects; by randomly sampled windows) |

## Citation

If you use this code, please cite the paper (details to be added on publication) and the GlucoBench benchmark:

```
@inproceedings{sergazinov2024glucobench,
  title     = {GlucoBench: Curated List of Continuous Glucose Monitoring Datasets with Prediction Benchmarks},
  author    = {Sergazinov, Renat and Chun, Elizabeth and Rogovchenko, Valeriya and Fernandes, Nathaniel and Kasman, Nicholas and Gaynanova, Irina},
  booktitle = {International Conference on Learning Representations},
  year      = {2024}
}
```

## License

Code in this repository is released under the MIT License (see `LICENSE`). The datasets and the GlucoBench repository are governed by their own licences.
