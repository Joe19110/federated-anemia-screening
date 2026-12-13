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
