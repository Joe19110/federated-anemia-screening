<<<<<<< HEAD
# Anemia screening in pregnancy: federated vs centralized learning (IFLS3-5 + Puskesmas Baja)

FL_anemia_paper.pdf             compiled 6-page IEEE paper (screening question)
FL_anemia_paper_overleaf.zip    upload to Overleaf (New Project > Upload Project) to edit
old_version_early_prediction/   the earlier paper on predicting 3rd-trimester anemia, kept in case it is needed
old_version_logistic_0703/      LaTeX of the first screening version (logistic regression, AUROC 0.703)
app/                            demo app: open a terminal in this folder, then
                                  pip install -r requirements.txt
                                  streamlit run app.py
results/                        every number used in the paper (CSV)

Research question (changed on 12 Dec 2026)
Can federated learning across Indonesian regions train an anemia screening model for pregnant
women, from measurements a health worker already takes (blood pressure, pulse, weight, trimester,
pregnancy history), as accurately as centralized training? The current Hb is the outcome and
is never used as a predictor. The old question (predicting 3rd-trimester anemia months ahead
from first-visit characteristics) is reported as a secondary result.

Main cohort: 1,638 pregnant women from IFLS3 (2000), IFLS4 (2007-08) and IFLS5 (2014-15),
566 anemic (WHO trimester cutoffs), split into 12 clients (3 waves x 4 regions).

Model (version 2, 12 Dec evening): ridge regression predicts each woman's Hb value; she is flagged
when her predicted Hb is low. Gestational age is now also entered in months (with a squared term).

Main results (50 grouped cross-validation folds)
  Centralized AUROC 0.718, FedAvg (200 rounds) 0.717, local-only 0.677, gradient boosting 0.701
  FedAvg minus centralized: -0.000 (95% of folds between -0.005 and +0.004); Hb predictions 0.03 g/dL apart
  Realistic limits: FedAvg with 10 rounds and Hb in raw units 0.616 (an optimizer artifact; with Hb
    standardized, 5 rounds reach 0.718); with differential privacy 0.713 (eps 10),
    0.700 (eps 3), 0.624 (eps 1)
  FedAvg beats local-only training in 11 of 12 clients (tie in the 12th); biggest gains in the smallest clients
  Permutation test p = 0.01; train on two waves and test on the third: AUROC 0.685 to 0.725
  To catch 80% of anemic women, flag predicted Hb below cutoff + 0.57 g/dL: 60% of women get tested
  Highest-risk fifth 61% anemic, lowest fifth 15%. At 90% sensitivity, specificity 0.29 vs 0.13 for
    clinical pallor signs and 0.26 for smartphone eye photos in published studies
  Adding 33,169 non-pregnant women as training data did not help (0.718)
Secondary (early prediction): AUROC 0.511 (IFLS5), 0.559 (three waves), 0.591 with earlier Hb.

IFLS2 (1997) has no gestational age for current pregnancies; the IFLS1 (1993) release has no Hb.
IFLS2 is only used for the earlier-wave Hb of women in IFLS3.

To rerun everything (needs pandas, scikit-learn, scipy, matplotlib):
  1. unzip hh14_all_dta.zip into a folder named ifls, hh07_all_dta.zip into ifls4,
     hh00_all_dta.zip into ifls3 and hh97dta.zip into ifls2, all inside one data folder
  2. python build_cohort.py ifls results tm3
  3. python build_cohort.py ifls results all
  4. python run_models.py results
  5. python run_models_all.py results .
  6. python sensitivity.py ifls results .
  7. python audit_puskesmas.py "DATA COMPBIO.xlsx" results/puskesmas_audit.csv
  8. python make_figures.py results fig
  9. python build_cohort.py ifls4 results tm3 4
 10. python build_cohort.py ifls4 results all 4
 11. python run_models_combined.py results . tm3
 12. python run_models_combined.py results . all
 13. python build_cohort.py ifls3 results tm3 3
 14. python build_cohort.py ifls3 results all 3
 15. python run_models_combined.py results . tm3 5,4,3
 16. python run_models_combined.py results . all 5,4,3
 17. python diag_w345.py results   (permutation test, drop-one-feature)
 18. python extra_features.py <data folder> results   (earlier-wave Hb, birth spacing, education)
 19. python better_predictors.py results .   (secondary: early prediction with earlier Hb)
 20. python screening_analysis.py <data folder> results .   (MAIN: screening cohort and main results)
 21. python screening_figures.py results fig .
 22. python screening_perclient.py results fig .   (per-client gain and ROC figure)
 23. python screening_participation.py results .   (3, 6 or 12 clients per round)
 Version 2 (the numbers now in the paper):
 24. python screening_more_features.py <data folder> results .   (gestational age, household, diet)
 25. python screening_explore2.py results .   (Hb regression vs yes/no label, outcome definitions)
 26. python screening_v2.py results .   (MAIN v2: all results, needs fl_reg.py next to it)
 27. python screening_v2_figures.py results fig
 28. python build_women.py <data folder> results   (33,169 non-pregnant women, extra training data)
 29. python test_pooled.py results .   (does that extra data help? it does not: 0.718)
 30. python screening_more2.py <data folder> results .   (medicine for anemia, mean of all earlier Hb,
     tuned penalty, ridge + boosting average: none beat 0.718)
 31. python ppg_analysis.py "<unzipped Hemoglobin Photoplethysmography Dataset folder>" results
     (finger light sensor, Puskesmas Jatiuwung, 68 adults: sensor alone AUROC 0.47, with age and sex 0.64,
      age and sex alone 0.63; testing must leave whole people out, a row split gives a fake 1.000)

Robustness checks added 13 Dec (in the paper and the app's main tab)
  Region test (region_transfer.py): trained on 3 regions, tested on the 4th, the AUROC fell by only
    0.003 to 0.014; FedAvg stayed within 0.005 of centralized. The 80%-sensitivity cutoff from other
    regions caught only 73% of anemic women in two regions, so each site needs its own cutoff.
  Real federation (flower_fedavg.py, needs: pip install flwr==1.46.0): one server and 12 client
    processes in Flower over gRPC, 50 folds. Same predictions as the simulation (within 1e-14 g/dL),
    about 14 s per training run. Flower telemetry is turned off in the script.
  Neural network (mlp_check.py, mlp_fl.py): centralized 0.717, FedAvg 5 local steps 0.716,
    20 local steps 0.709, FedProx 0.709, local-only 0.635. FedAvg beat local-only in all 12 clients.

Eastern Indonesia test added 13 Dec evening (build_east.py, east_test.py; data: IFLS East 2012 hhe12_all.zip)
  129 pregnant women in 7 eastern provinces, 66 anemic (51%, against 35% in IFLS). Trained on IFLS, the model
  reached AUROC 0.62 (0.52 to 0.71) and predicted Hb 0.39 g/dL too high; its cutoff caught 74% of anemic women.
  The east as a 13th FedAvg client: 0.62 (no gain). A site-specific shift removed the bias, but then about 90%
  of women were flagged, close to testing everyone.

Review fixes, 13 Dec night (feedback_checks.py)
  Mean-Hb baseline RMSE 1.37, so the 10-round result (RMSE 2.18, AUROC 0.616) was an optimizer artifact; with Hb
  standardized FedAvg reaches 0.718 in 5 rounds. DP schedule without noise 0.717, so DP losses are noise: 0.003,
  0.017, 0.093 at eps 10, 3, 1. Without the earlier-survey Hb: 0.698 (FedAvg 0.698); east 0.614 with that model.
  Learning curve 25/50/75/100%: 0.695, 0.709, 0.715, 0.718. One-shot X'X/X'y ridge equals centralized exactly.
  Penalty by inner CV (mostly 100 or 300) changed AUROC by < 0.001.

Puskesmas data page (added 13 Dec night): in the app's sidebar. Upload the e-Kohort register as it is
(names and NIK are dropped on reading, duplicate rows removed), or add one woman by hand and get a
screening estimate. Both go into a local database, app/local_data/puskesmas.db, which never leaves the
computer. Tab 4 builds the report for the engineers (HTML) and client_summary.json (aggregates only).
For a demo, use the two synthetic files in app/demo (random values, no real patients).

One-command runs (added 13 Dec night): run_all.py
  python run_all.py --data real --quick --app        uses out/ (real cohorts, already here), about 2 minutes
  python run_all.py --data synthetic --quick --app   what a grader without IFLS sees, about 2 minutes
  python run_all.py --data real --app-only           just open the app on the last real run
  python run_all.py --check                          lists installed packages and what data is present
out/ holds the real IFLS-derived cohorts. They stay on this laptop and are not in any zip.

Screening portal (13 Dec, 22:15): the first page when the app opens; results are on "Research results"
  Puskesmas staff log in with province, city and Puskesmas name (no password): upload a register or add a woman,
  see the priority list (register numbers of women to test first), enter Hb results, which go to the engineers.
  Engineers log in with the password "engineer": overview per Puskesmas, how the model is doing on confirmed
  results, FedAvg retraining across Puskesmas, publish a new version, reset for a fresh demo.
=======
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
>>>>>>> 41af75e5f5fcdcdbc783532f6c35b445947686db
