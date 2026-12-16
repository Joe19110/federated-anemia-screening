# Federated anemia screening in pregnancy (IFLS + Puskesmas)

Code for the study *Federated vs. centralized learning for anemia screening of pregnant women in
Indonesia*. It holds the analysis pipeline behind every number in the paper and an interactive demo app.
**No individual-level data is included** (see [Data](#data)); the `results/` folder holds summary results
only, and the demo ships with aggregate model files so it runs without the restricted data.

Authors: Evelyn Jane Sutjiadi, Joelliane Anggra, Ethan Jeremy Sutjiadi, Nunung Nurul Qomariyah, Feri Setiawan.

## The question

Can federated learning across Indonesian regions train an anemia screening model for pregnant women, from
measurements a health worker already takes at an antenatal visit (gestational age, age, gravida, height,
weight, BMI, blood pressure, pulse, iron tablets, symptoms, education, region, and an earlier-survey Hb when
one exists), as accurately as centralized training? The current Hb is the **outcome** and is never a predictor.

A ridge model predicts each woman's Hb; she is flagged when her predicted Hb is low (risk = trimester cutoff −
predicted Hb). Main cohort: **1,638 pregnant women** from IFLS3 (2000), IFLS4 (2007–08) and IFLS5 (2014–15),
566 anemic by WHO trimester cutoffs, split into **12 clients** (3 waves × 4 regions).

### Headline results (50 grouped CV folds)

| Method | AUROC |
|---|---|
| Centralized | 0.718 |
| FedAvg (200 rounds) | 0.717 |
| Gradient boosting | 0.701 |
| Local-only | 0.677 |

FedAvg matches centralized (per-fold difference −0.000, 95% between −0.005 and +0.004; predicted Hb within
0.03 g/dL). Differential privacy costs accuracy only through its noise: 0.713 / 0.700 / 0.624 at ε = 10 / 3 / 1.
FedAvg beats local-only in 11 of 12 clients, most in the smallest. Permutation test p = 0.01. The secondary
early-prediction analysis (predicting third-trimester anemia from first-visit traits) is near chance
(AUROC ≈ 0.51–0.59) and is reported as a negative result.

## Setup

Python 3.10+.

```
pip install -r requirements.txt            # analysis + demo app
pip install -r requirements-flower.txt     # only for the real-federation Flower run
```

## Quick start

Run the whole pipeline with one command. Without the IFLS data you can still exercise every step on a
synthetic copy:

```
python run_all.py --data synthetic --quick --app   # no real data needed; ~2-5 min, then opens the app
python run_all.py --check                           # list installed packages and what data is present
python run_all.py --data real --quick --app         # re-run on real cohorts already in out/, then open the app
python run_all.py --data real --build <IFLS_ROOT> --quick   # build cohorts from raw IFLS, then run
python run_all.py --data real                        # full 50 folds, as in the paper (slower)
```

`--quick` uses 1 repeat of 5 folds instead of 10 (and fewer permutations / rounds); the methods are identical,
only the number of repeats changes. Real results go to `out/`, synthetic results to `synthetic_out/`; the two
are never mixed.

## Repository layout

```
run_all.py            one-command runner for the whole pipeline
src/
  lib/                shared code imported by the scripts (federated trainers, preprocessing)
                        run_models_lib.py  fl_reg.py  mlp_fl.py
  build/              build cohorts from raw IFLS .dta files
                        build_cohort.py  build_women.py  build_east.py  extra_features.py
  screening/          MAIN analysis (the paper's numbers)
                        screening_analysis.py  screening_more_features.py
                        screening_v2.py  screening_v2_figures.py
  robustness/         region transfer, neural net, eastern Indonesia, review checks, sensitivity
                        region_transfer.py  mlp_check.py  east_test.py  feedback_checks.py
                        sensitivity.py  screening_explore2.py  screening_more2.py
  secondary/          early-prediction analysis (secondary, negative result)
                        run_models.py  run_models_combined.py  better_predictors.py
                        diag_w345.py  test_pooled.py
  federated/          real federation with Flower (1 server + 12 client processes over gRPC)
                        flower_fedavg.py
  other_data/         finger-sensor (PPG) and Puskesmas register audit
                        ppg_analysis.py  audit_puskesmas.py
  demo/               export the app model, make synthetic / demo data
                        export_screening_model.py  make_synthetic_data.py  make_demo_files.py
app/                  the Streamlit demo (see below)
results/              summary results only: per-fold scores, per-client scores, tables, figure data
```

`out/` (real cohorts), `fig/`, raw `dataset/` and the app's `app/local_data/` database are produced locally
and are not committed (see `.gitignore`).

## Pipeline (manual)

`run_all.py` runs these for you; the order matters because each step reads the previous outputs. `<IFLS>` is
the folder that contains `ifls`, `ifls4`, `ifls3`, `ifls2`; `out` is the output folder; `src/lib` is passed so
the scripts find the shared library modules.

**Main analysis**

```
python src/build/build_cohort.py <IFLS>/ifls  out all
python src/build/build_cohort.py <IFLS>/ifls4 out all 4
python src/build/build_cohort.py <IFLS>/ifls3 out all 3
python src/build/extra_features.py <IFLS> out
python src/screening/screening_analysis.py <IFLS> out src/lib        # builds the 1,638-woman cohort
python src/screening/screening_more_features.py <IFLS> out src/lib   # gestational age, household, diet
python src/screening/screening_v2.py out src/lib                     # MAIN: all methods + tests
python src/screening/screening_v2_figures.py out fig
```

**Robustness**

```
python src/robustness/region_transfer.py out src/lib     # train on 3 regions, test on the 4th
python src/robustness/mlp_check.py out src/lib            # small neural network
python src/build/build_east.py <IFLS East hhe12 folder> out
python src/robustness/east_test.py out src/lib            # train on IFLS, test in eastern Indonesia
pip install -r requirements-flower.txt
python src/federated/flower_fedavg.py run out src/lib 10  # real Flower federation, 50 folds
```

**Secondary (early prediction) and other data**

```
python src/build/build_women.py <IFLS> out ; python src/secondary/test_pooled.py out src/lib
python src/secondary/run_models.py out ; python src/secondary/run_models_combined.py out src/lib all 5,4,3
python src/other_data/ppg_analysis.py "<Mendeley PPG folder>" out      # finger sensor
python src/other_data/audit_puskesmas.py <register.xlsx> out/puskesmas_audit.csv
```

`src/demo/export_screening_model.py out app/data/screening_model.json` writes the aggregate model the demo's
screening portal uses.

## Demo app

```
pip install -r app/requirements.txt
streamlit run app/app.py
```

The app opens on the **screening portal** and has a second page, **Research results**, in the sidebar.

- **Screening portal** (`app/portal.py`). *Puskesmas staff* log in with province, city and Puskesmas name
  (no password), upload an antenatal register (names and NIK are dropped on read, duplicate rows removed) or
  add one woman by hand, see the priority list of whom to test first, and enter Hb results. *Engineers* log in
  with the password `engineer` (override with `FL_ENGINEER_PASSWORD`): per-Puskesmas overview, how the model is
  doing against confirmed results, FedAvg retraining across Puskesmas, and publishing a new model version.
  Everything stays in `app/local_data/puskesmas.db` on the computer; no data leaves it. Two synthetic registers
  in `app/demo/` let you try it with no real patients.
- **Research results** (`app/results.py`) reads the committed aggregates in `app/data/` and reproduces the
  paper's tables and figures, plus a live FedAvg/FedProx/DP trainer you can run in the browser.

The demo runs on a fresh clone: `app/data/` holds only aggregates (the same kind of summary CSVs as `results/`,
plus the exported model), so no restricted data is needed.

## Data

None of the restricted or individual-level data is in this repo.

- **IFLS** (RAND, [rand.org](https://www.rand.org) → Indonesian Family Life Survey → *Register to Download
  Data*): IFLS3 `hh00_all_dta.zip`, IFLS4 `hh07_all_dta.zip`, IFLS5 `hh14_all_dta.zip`, IFLS2 `hh97dta.zip`.
  Unzip each so the `.dta` files sit directly inside folders named `ifls` (IFLS5), `ifls4`, `ifls3`, `ifls2`
  under one data root. (IFLS2 is used only for the earlier-wave Hb of women in IFLS3; IFLS1 has no Hb.)
- **IFLS East 2012** (SurveyMETER, [surveymeter.org](https://surveymeter.org/en/data_sakertim), `hhe12_all.zip`).
- **Puskesmas Baja registers** — confidential, not included.
- **Finger-sensor (PPG)** — public (Abuzairi et al., Mendeley Data, doi 10.17632/xdrwrh9zbk.2).

`python run_all.py --check --build <IFLS_ROOT>` reports which raw files are present and where to move them.

## Testing rule

All cross-validation keeps each woman entirely in training or entirely in testing (grouped by woman).
Splitting rows at random would let a model see the same woman on both sides and inflate the scores.
