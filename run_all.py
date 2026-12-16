"""Run every analysis in the paper in one go, on the real data or on the synthetic copy.

  python run_all.py --data synthetic --quick     # no real data needed; about 2-5 minutes
  python run_all.py --check --build D:/ifls_data  # check packages and raw IFLS files, run nothing
  python run_all.py --data real --build D:/ifls_data --quick   # build the cohorts from raw IFLS, then run
  python run_all.py --data real --quick          # re-run on cohorts already built in out/
  python run_all.py --data real                  # the full 50 folds, as in the paper (much longer)
  add --app to open the demo app on the results afterwards, --no-flower to skip the Flower run,
  or use --app-only to open the app on results from an earlier run without running anything

--quick uses 1 repeat of 5 folds instead of 10 repeats (50 folds), 20 permutations instead of 100,
60 convergence rounds instead of 300 and 2 Flower folds. The methods are the same; only the number
of repeats changes, so the means move a little and the intervals are wider.

Synthetic results are written to synthetic_out/ and never mixed with the real results in out/.
"""
import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# raw files each build script reads; unzip each archive so the .dta files sit directly in the folder
RAW = {
    "ifls": ("IFLS5, hh14_all_dta.zip from RAND", ["b2_kr", "b3a_dl1", "b3b_fm2", "b3b_kk1", "b3b_km", "b3b_ma2",
                                                  "b4_ch1", "bk_sc1", "bus_us", "ptrack"]),
    "ifls4": ("IFLS4, hh07_all_dta.zip from RAND", ["b2_kr", "b3a_dl1", "b3b_fm", "b3b_kk1", "b3b_km", "b3b_ma2",
                                                   "b4_ch1", "bk_sc", "bus1_1", "bus1_2", "bus2_2", "ptrack"]),
    "ifls3": ("IFLS3, hh00_all_dta.zip from RAND", ["b2_kr", "b3a_dl1", "b3b_kk", "b3b_km", "b3b_ma1", "b4_ch1",
                                                   "bk_sc", "bus1_1", "bus2_1", "ptrack"]),
    "ifls2": ("IFLS2, hh97dta.zip from RAND (earlier Hb only)", ["bus_1"]),
    "iflse": ("IFLS East, hhe12_all.zip from SurveyMETER", ["B3A_DL1", "B3B_KK1", "B3B_MA2", "B4_CH1", "B4_CH2",
                                                           "BUS_US1", "BUS_US2", "BUS_US3", "htrack", "ptrack"]),
}
COHORT_COLS = ["pid", "client", "wave", "region", "trimester", "us13", "anemia", "tri2", "tri3", "ga", "ga2", "age",
               "gravida", "height", "urban", "weight", "bmi", "sbp", "dbp", "pulse", "iron", "iron_n", "any_anc",
               "education", "n_symptoms", "self_health", "days_bed", "reg_Sumatra", "reg_Bali-NusaTenggara",
               "reg_Kalimantan-Sulawesi-East", "prior_hb", "prior_hb_missing"]


def has(module):
    return importlib.util.find_spec(module) is not None


def check_raw(root):
    """Return the missing raw files under root, matching names without regard to case."""
    missing = []
    for folder, (what, files) in RAW.items():
        d = Path(root) / folder
        have = {p.stem.lower() for p in d.glob("*.dta")} if d.is_dir() else set()
        miss = [f for f in files if f.lower() not in have]
        print(f"  {folder:6} {what:45} {'OK' if not miss else 'missing ' + ', '.join(f + '.dta' for f in miss)}")
        if miss and d.is_dir():
            want = {f.lower() for f in files}
            deeper = sorted({p.parent for p in d.rglob("*.dta") if p.stem.lower() in want and p.parent != d})
            if deeper:
                print(f"         found them in {deeper[0]}: move the .dta files up into {d}")
        missing += [f"{folder}/{f}.dta" for f in miss]
    return missing


def check(a):
    print("Python", sys.version.split()[0])
    for m, pip in [("numpy", "numpy"), ("pandas", "pandas"), ("scipy", "scipy"), ("sklearn", "scikit-learn"),
                   ("matplotlib", "matplotlib"), ("streamlit", "streamlit"), ("openpyxl", "openpyxl"),
                   ("flwr", "flwr (optional, requirements-flower.txt)")]:
        if has(m):
            mod = __import__(m)
            print(f"  {pip:40} {getattr(mod, '__version__', 'installed')}")
        else:
            print(f"  {pip:40} NOT INSTALLED")
    out = HERE / "out"
    for f in ["screening_cohort_plus.csv", "east_cohort.csv"]:
        print(f"  out/{f:35} {'found' if (out / f).exists() else 'not built yet'}")
    if a.build:
        print(f"Raw data under {a.build}:")
        check_raw(a.build)


def run(title, args, env):
    print(f"\n=== {title}\n    python {' '.join(args)}", flush=True)
    t = time.time()
    r = subprocess.run([sys.executable] + args, cwd=HERE, env=env)
    took = time.time() - t
    print(f"--- {'done' if r.returncode == 0 else 'FAILED'} in {took:.0f} s", flush=True)
    return r.returncode == 0, took


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--out", help="results folder (default synthetic_out or out)")
    ap.add_argument("--quick", action="store_true", help="5 folds instead of 50")
    ap.add_argument("--no-flower", action="store_true", help="skip the Flower run")
    ap.add_argument("--app", action="store_true", help="open the demo app on these results at the end")
    ap.add_argument("--build", metavar="IFLS_ROOT", help="with --data real: first build the cohorts from the raw "
                    "IFLS folders ifls, ifls4, ifls3, ifls2 and iflse under this folder")
    ap.add_argument("--check", action="store_true", help="only check packages and data, then stop")
    ap.add_argument("--app-only", action="store_true", help="open the app on results already in the folder")
    a = ap.parse_args()
    if a.check:
        check(a)
        return 0

    out = Path(a.out or ("synthetic_out" if a.data == "synthetic" else "out"))
    out = out if out.is_absolute() else HERE / out
    env = dict(os.environ, FL_QUICK="1" if a.quick else "0", FLWR_TELEMETRY_ENABLED="0", MPLBACKEND="Agg")

    missing = [m for m in ["numpy", "pandas", "scipy", "sklearn", "matplotlib"] if not has(m)]
    if missing:
        sys.exit(f"Missing packages: {', '.join(missing)}. Run: pip install -r requirements.txt")

    if a.data == "synthetic":
        if not (out / "screening_cohort_plus.csv").exists():
            run("Make the synthetic data", ["src/demo/make_synthetic_data.py", str(out)], env)
        print(f"\nSYNTHETIC DATA in {out}: the numbers below show that the code runs. They are not the paper's results.")
    elif a.build:
        print(f"Checking the raw files under {a.build}:")
        if [m for m in check_raw(a.build) if not m.startswith("iflse")]:
            sys.exit("Some IFLS files are missing (see above). Unzip each archive into its folder.")
        out.mkdir(parents=True, exist_ok=True)
        R = a.build
        for mode in ["tm3", "all"]:
            for folder, wave in [("ifls", "5"), ("ifls4", "4"), ("ifls3", "3")]:
                run(f"Build the cohort: IFLS{wave}, {mode}", ["src/build/build_cohort.py", f"{R}/{folder}", str(out), mode, wave], env)
        for title, args in [("Earlier pregnancies, earlier Hb, education", ["src/build/extra_features.py", R, str(out)]),
                            ("Screening cohort: 1,638 pregnant women", ["src/screening/screening_analysis.py", R, str(out), "src/lib"]),
                            ("Visit measurements, care history, symptoms", ["src/screening/screening_more_features.py", R, str(out), "src/lib"])]:
            if not run(title, args, env)[0]:
                sys.exit("The build stopped. See the error above.")
        if (Path(R) / "iflse").is_dir():
            run("Eastern cohort (IFLS East)", ["src/build/build_east.py", f"{R}/iflse", str(out)], env)
    elif not (out / "screening_cohort_plus.csv").exists():
        sys.exit(f"{out / 'screening_cohort_plus.csv'} is missing. Build it from the IFLS files first "
                 "(README, 'Main analysis' steps 1-5), or use --data synthetic.")

    steps = [("Main analysis: centralized, FedAvg, FedProx, DP-FedAvg, local-only, boosting, permutation, "
              "temporal, convergence", ["src/screening/screening_v2.py", str(out), "src/lib"]),
             ("Figures", ["src/screening/screening_v2_figures.py", str(out), str(out)]),
             ("Train on three regions, test on the fourth", ["src/robustness/region_transfer.py", str(out), "src/lib"]),
             ("Small neural network: centralized, FedAvg, FedProx, local-only", ["src/robustness/mlp_check.py", str(out), "src/lib"])]
    if (out / "east_cohort.csv").exists():
        steps.append(("Eastern Indonesia test (IFLS East)", ["src/robustness/east_test.py", str(out), "src/lib"]))
        steps.append(("Review checks (baseline RMSE, 10 rounds standardized, DP without noise, learning curve)",
                      ["src/robustness/feedback_checks.py", str(out), "src/lib"]))
    else:
        print(f"\n{out / 'east_cohort.csv'} is missing, so the eastern test and the review checks are skipped "
              "(README: build_east.py).")
    steps.append(("Model file for the app", ["src/demo/export_screening_model.py", str(out), str(out / "screening_model.json")]))
    if not a.no_flower:
        if has("flwr"):
            steps.append(("Real federation with Flower: 1 server and 12 client processes",
                          ["src/federated/flower_fedavg.py", "run", str(out), "src/lib", "1" if a.quick else "10"]))
        else:
            print("\nFlower is not installed, so that run is skipped (pip install -r requirements-flower.txt).")

    if a.app_only:
        steps, a.app = [], True
    results = []
    for title, args in steps:
        ok, took = run(title, args, env)
        results.append((title, ok, took))
    print("\n=== Summary")
    for title, ok, took in results:
        print(f"  {'OK  ' if ok else 'FAIL'} {took:5.0f} s  {title}")
    summ = out / "v2_summary.csv"
    if summ.exists():
        import pandas as pd
        s = pd.read_csv(summ)
        s["set"] = s["set"].ffill()
        main_rows = s[s.set.str.startswith("5")][["method", "auroc"]]
        print(f"\nMain table ({'synthetic data' if a.data == 'synthetic' else 'real data'}"
              f"{', quick' if a.quick else ''}):")
        print(main_rows.to_string(index=False))

    if a.app:
        app_data = out / "app_data"
        app_data.mkdir(exist_ok=True)
        for f in out.glob("v2_*.csv"):
            shutil.copy(f, app_data / f.name)
        import pandas as pd
        pd.read_csv(out / "screening_cohort_plus.csv")[COHORT_COLS].to_csv(app_data / "v2_cohort.csv", index=False)
        if (out / "SYNTHETIC.txt").exists():
            shutil.copy(out / "SYNTHETIC.txt", app_data / "SYNTHETIC.txt")
        print(f"\nOpening the app on {app_data} at http://localhost:8501 (Ctrl+C to stop). "
              "The results are on the 'Research results' page in the sidebar.")
        import threading
        import webbrowser
        threading.Timer(4, lambda: webbrowser.open("http://localhost:8501")).start()
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(HERE / "app" / "app.py"),
                        "--server.headless", "true", "--server.port", "8501", "--browser.gatherUsageStats", "false"],
                       cwd=HERE, env=dict(env, FL_APP_DATA=str(app_data)))
    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
