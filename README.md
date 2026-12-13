# Supplementary code: Federated learning for anemia screening of pregnant women in Indonesia

Evelyn Jane Sutjiadi, Joelliane Anggra, Ethan Jeremy Sutjiadi, Nunung Nurul Qomariyah, Feri Setiawan

This archive holds the code behind every number in the paper and the demo app. It holds no individual-level data:

- IFLS data may not be redistributed. Register for free at RAND (rand.org, Indonesian Family Life Survey, "Register to Download Data") and download IFLS3 (hh00_all_dta.zip), IFLS4 (hh07_all_dta.zip), IFLS5 (hh14_all_dta.zip) and IFLS2 (hh97dta.zip).
- IFLS East 2012 (eastern provinces) is free from SurveyMETER (surveymeter.org/en/data_sakertim, file hhe12_all.zip); it is not included either.
- The Puskesmas Baja registers are confidential and are not included.
- The finger-sensor data is public (Abuzairi et al., Mendeley Data, doi 10.17632/xdrwrh9zbk.2).

`results/` holds summary results only: per-fold scores, per-client scores, tables and figure data.

## Setup

Python 3.10 or newer: `pip install -r requirements.txt` (add `requirements-flower.txt` only for the Flower run)

Unzip the IFLS archives into one data folder as `ifls` (IFLS5), `ifls4`, `ifls3` and `ifls2`.

## Main analysis (the numbers in the paper)

    python build_cohort.py <data>/ifls out all
    python build_cohort.py <data>/ifls4 out all 4
    python build_cohort.py <data>/ifls3 out all 3
    python extra_features.py <data> out
    python screening_analysis.py <data> out .        # builds the 1,638-woman screening cohort
    python screening_more_features.py <data> out .   # gestational age, household, diet
    python screening_v2.py out .                     # MAIN: centralized, FedAvg, FedProx, DP-FedAvg,
                                                     # local-only, boosting; permutation, temporal,
                                                     # participation, convergence, coefficients
    python screening_v2_figures.py out fig

`fl_reg.py` holds the federated ridge regression (FedAvg, FedProx, DP-FedAvg with zCDP accounting).
`run_models_lib.py` holds shared preprocessing and the logistic federated trainer.

## Robustness checks (final version)

    python region_transfer.py out .        # train on 3 regions, test on the 4th (centralized and FedAvg)
    python mlp_check.py out .              # small neural network: centralized, FedAvg (5/20 local steps),
                                           # FedProx, local-only, same 50 folds (mlp_fl.py holds the model)
    python build_east.py <IFLS East hhe12 folder> out   # 129 pregnant women in 7 eastern provinces (2012)
    python east_test.py out .              # train on IFLS3-5, test in eastern Indonesia; eastern site as a
                                           # 13th FedAvg client; site-specific shift of the model
    pip install -r requirements-flower.txt
    python flower_fedavg.py run out . 10   # real federation in Flower: 1 server + 12 client processes over
                                           # gRPC on this computer, 50 folds; compares with the simulation

`flower_fedavg.py` turns off Flower's usage telemetry (FLWR_TELEMETRY_ENABLED=0). Each client process reads
only its own file, and the scaling statistics are built from per-client sums.

## Other analyses in the paper

    python build_women.py <data> out ; python test_pooled.py out .      # 33,169 non-pregnant women
    python screening_explore2.py out .                                   # Hb regression vs label, outcomes
    python screening_more2.py <data> out .                               # medication, earlier Hb, tuning
    python ppg_analysis.py <Mendeley dataset folder> out                 # finger sensor
    python audit_puskesmas.py <register xlsx> out/puskesmas_audit.csv    # register audit (data not shared)

Secondary analysis (early prediction of third-trimester anemia):

    python build_cohort.py <data>/ifls out tm3 ; python run_models.py out ; python sensitivity.py <data>/ifls out .
    python build_cohort.py <data>/ifls4 out tm3 4 ; python build_cohort.py <data>/ifls3 out tm3 3
    python run_models_combined.py out . tm3 5,4,3 ; python diag_w345.py out
    python better_predictors.py out .

Earlier versions kept for reference: screening_figures.py, screening_perclient.py, screening_participation.py,
run_models_all.py, make_figures.py.

## Demo app

The app reads its data from `app/data/`. After running the main analysis and the robustness checks, copy `out/v2_*.csv` there and save the
cohort as `app/data/v2_cohort.csv` (see `app/app.py` for the columns), then run `streamlit run app/app.py`.

## Testing rule

All testing keeps each woman entirely in training or entirely in testing (grouped cross-validation by woman).
Splitting rows at random would let the model see the same woman on both sides and inflate the scores.
