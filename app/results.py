"""Demo app: federated vs centralized learning for anemia screening in pregnancy (IFLS3-5),
plus the secondary early-prediction analysis (third-trimester anemia, IFLS5).

Run:  pip install -r requirements.txt
      streamlit run app.py
This is the "Research results" page; app.py opens it from the sidebar. The results need the CSV files in the
"data" folder next to this file. The screening portal (portal.py, the first page) works without them: it uploads a register, removes duplicate rows,
takes one woman's entry by hand, keeps both in a local SQLite database and builds the report for the engineers.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import os  # noqa: E402
DATA = Path(os.environ.get("FL_APP_DATA", Path(__file__).parent / "data"))  # run_all.py --app points this elsewhere
# True only when the data folder was produced by make_synthetic_data.py (it drops a SYNTHETIC.txt marker).
# The committed app/data/ holds the real aggregates, so the banner below stays off there; it fires when the
# app is opened on a synthetic run, e.g. `python run_all.py --data synthetic --quick --app`.
SYNTHETIC = (DATA / "SYNTHETIC.txt").exists()
FEATS = ["age", "gravida", "height", "tm1_visits", "urban"]
LABELS = {"age": "Age (years)", "gravida": "Gravida", "height": "Height (cm)",
          "tm1_visits": "1st-trimester visits", "urban": "Urban (0/1)"}
L2 = 1.0

SFEATS = ["tri2", "tri3", "ga", "ga2", "age", "gravida", "height", "urban", "weight", "bmi", "sbp", "dbp", "pulse",
          "iron", "iron_n", "any_anc", "education", "n_symptoms", "self_health", "days_bed",
          "reg_Sumatra", "reg_Bali-NusaTenggara", "reg_Kalimantan-Sulawesi-East", "prior_hb", "prior_hb_missing"]
ALPHA = 10.0


@st.cache_data
def load_screen():
    return {k: pd.read_csv(DATA / f"v2_{k}.csv") for k in
            ["cohort", "cv_folds", "summary", "paired", "temporal", "operating_points", "permutation",
             "perclient", "participation"]}


def reg_grad(w, X, y, n_total):
    e = X @ w[1:] + w[0] - y
    g = np.empty_like(w)
    g[0] = e.sum()
    g[1:] = X.T @ e + ALPHA * w[1:] * (len(y) / n_total)
    return g / len(y)


def dp_sigma(eps, delta, steps):
    L = np.log(1 / delta)
    rho = (-np.sqrt(L) + np.sqrt(L + eps)) ** 2
    return np.sqrt(steps / (2 * rho))


@st.cache_data
def load():
    return (pd.read_csv(DATA / "cohort_tm3.csv"), pd.read_csv(DATA / "cv_folds.csv"),
            pd.read_csv(DATA / "puskesmas_audit.csv"), pd.read_csv(DATA / "cohort_all.csv"),
            pd.read_csv(DATA / "all_cv_folds.csv"), pd.read_csv(DATA / "combined_tm3_cv_folds.csv"),
            pd.read_csv(DATA / "combined_all_cv_folds.csv"), pd.read_csv(DATA / "cohort_tm3_w4.csv"),
            pd.read_csv(DATA / "cohort_all_w4.csv"), pd.read_csv(DATA / "combined_w345_tm3_cv_folds.csv"),
            pd.read_csv(DATA / "combined_w345_all_cv_folds.csv"), pd.read_csv(DATA / "cohort_tm3_w3.csv"),
            pd.read_csv(DATA / "cohort_all_w3.csv"), pd.read_csv(DATA / "combined_w345_tm3_permutation.csv"))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def grad(w, X, y, n_total):
    e = sigmoid(X @ w[1:] + w[0]) - y
    g = np.empty_like(w)
    g[0] = e.sum()
    g[1:] = X.T @ e + L2 * w[1:] * (len(y) / n_total)
    return g / len(y)


def fed_train(clients, n_total, rounds, epochs, lr, mu, track=None):
    w = np.zeros(clients[0][0].shape[1] + 1)
    sizes = np.array([len(c[1]) for c in clients], float)
    hist = []
    for _ in range(rounds):
        ws = []
        for X, y in clients:
            wl = w.copy()
            for _ in range(epochs):
                wl -= lr * (grad(wl, X, y, n_total) + mu * (wl - w))
            ws.append(wl)
        w = np.average(ws, axis=0, weights=sizes)
        if track is not None:
            Xte, yte = track
            hist.append(roc_auc_score(yte, sigmoid(Xte @ w[1:] + w[0])))
    return w, hist


def prep(Xtr, Xte):
    med = np.nanmedian(Xtr, axis=0)
    Xtr, Xte = np.where(np.isnan(Xtr), med, Xtr), np.where(np.isnan(Xte), med, Xte)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    return (Xtr - mu) / sd, (Xte - mu) / sd, med, mu, sd


SCREEN_NEEDED = [f"v2_{k}.csv" for k in ["cohort", "cv_folds", "summary", "paired", "temporal", "operating_points",
                                          "permutation", "perclient", "participation"]]
EARLY_NEEDED = ["cohort_tm3.csv", "cv_folds.csv", "puskesmas_audit.csv", "cohort_all.csv", "all_cv_folds.csv",
                "combined_tm3_cv_folds.csv", "combined_all_cv_folds.csv", "cohort_tm3_w4.csv", "cohort_all_w4.csv",
                "combined_w345_tm3_cv_folds.csv", "combined_w345_all_cv_folds.csv", "cohort_tm3_w3.csv",
                "cohort_all_w3.csv", "combined_w345_tm3_permutation.csv"]
missing = [f for f in SCREEN_NEEDED if not (DATA / f).exists()]
if missing:
    st.title("Anemia screening in pregnancy: federated vs centralized learning")
    st.error(f"The results pages need {len(missing)} files in {DATA} that are not there "
             f"({', '.join(missing[:4])}{', ...' if len(missing) > 4 else ''}). They come from IFLS records, so "
             "they are not shipped. Run `python run_all.py --data synthetic --quick --app` to see the app on "
             "synthetic data, or build the real results as the README describes.")
    st.info("The screening portal (first page in the sidebar) works without these files.")
    st.stop()
EARLY_OK = all((DATA / f).exists() for f in EARLY_NEEDED)
EARLY_MSG = ("This tab shows the secondary early-prediction analysis. Its files (cohort_tm3.csv and others) are "
             "not in this data folder.")
if EARLY_OK:
    (df, folds, audit, df_all, folds_all, folds_c3, folds_call, df_w4, df_all_w4,
     folds_w3t, folds_w3a, df_w3, df_all_w3, perm) = load()
    regions = sorted(df.region.unique())

st.title("Anemia screening in pregnancy: federated vs centralized learning")
if SYNTHETIC:
    st.warning("SYNTHETIC DATA. These results come from random data made by make_synthetic_data.py. They show "
               "that the code runs and are not the results in the paper.")
st.caption("Main question: can federated learning across Indonesian regions train a screening model from "
           "routine antenatal measurements (no blood test) as well as centralized training? "
           "Data: IFLS3, IFLS4 and IFLS5. The later tabs hold the secondary early-prediction analysis.")

tab0, tab0b, tab1, tab2, tab3, tab5, tab6, tab4 = st.tabs(
    ["Screening results (main)", "Screening: train it live", "Early prediction: cohort",
     "Early prediction: results", "Early prediction: train live", "All trimesters (n=597)",
     "More survey waves", "Puskesmas register audit"])

S = load_screen()
sdf = S["cohort"]

with tab0:
    c = st.columns(4)
    c[0].metric("Pregnant women", f"{len(sdf):,}")
    c[1].metric("Anemic", f"{int(sdf.anemia.sum())} ({sdf.anemia.mean():.1%})")
    c[2].metric("Clients (wave x region)", sdf.client.nunique())
    summ = S["summary"].copy()
    summ["set"] = summ["set"].ffill()
    s_main = summ[summ.set.str.startswith("5")].set_index("method")
    c[3].metric("AUROC centralized / FedAvg",
                f"{s_main.loc['Centralized', 'auroc']:.3f} / {s_main.loc['FedAvg', 'auroc']:.3f}")
    st.markdown("The model predicts each woman's **Hb value** from things a health worker has at the visit: "
                "gestational age, age, gravida, height, weight, BMI, blood pressure, pulse, iron tablets and "
                "visits so far, symptoms, self-rated health, education, region, and an Hb from an earlier survey "
                "wave when there is one. Her risk score is her trimester cutoff minus her predicted Hb. "
                "The current Hb is the outcome and is never a predictor.")
    left, right = st.columns(2)
    with left:
        st.subheader("AUROC over 50 grouped CV folds")
        f = S["cv_folds"][S["cv_folds"].set.str.startswith("5")]
        order = ["Centralized", "FedAvg", "FedAvg, 10 rounds", "DP-FedAvg, eps=10", "DP-FedAvg, eps=3",
                 "DP-FedAvg, eps=1", "Local-only", "Gradient boosting"]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.boxplot([f[f.method == m].auroc for m in order])
        ax.set_xticks(range(1, len(order) + 1),
                      ["Central", "FedAvg", "FedAvg\n10 rnds", "DP\neps=10", "DP\neps=3", "DP\neps=1",
                       "Local", "GBM"], fontsize=7)
        ax.axhline(0.5, ls="--", color="grey"); ax.set_ylabel("AUROC")
        st.pyplot(fig)
        st.caption("FedAvg matches centralized training, as expected for a convex model (clients could even send "
                   "X'X and X'y once). The 10-round box uses Hb in raw units and is an optimizer artifact: with Hb "
                   "standardized, 5 rounds reach 0.718. Strong privacy noise (small epsilon) is the real cost; the "
                   "same DP schedule without noise reaches 0.717.")
        st.dataframe(S["paired"], hide_index=True)
    with right:
        st.subheader("Each client: local-only vs FedAvg")
        pc = S["perclient"]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        x = np.arange(len(pc))
        ax.bar(x - 0.2, pc["Local-only"], 0.4, label="Local-only", color="#9a9a9a")
        ax.bar(x + 0.2, pc["FedAvg"], 0.4, label="FedAvg", color="#2a9d8f")
        ab = {"Java": "Jv", "Sumatra": "Sm", "Bali-NusaTenggara": "BN", "Kalimantan-Sulawesi-East": "KS"}
        ax.set_xticks(x, [f"{ab[c.split(' ', 1)[1]]}{c[4]}\n{n}" for c, n in zip(pc.client, pc.n)], fontsize=6)
        ax.axhline(0.5, ls=":", color="red"); ax.set_ylim(0.4, 0.88); ax.legend(fontsize=7)
        st.pyplot(fig)
        st.caption("Clients sorted from smallest to largest. The gain from federation is biggest for small clients.")
        st.dataframe(pc, hide_index=True)
    st.dataframe(summ, hide_index=True)
    a, b, c3 = st.columns(3)
    with a:
        st.subheader("Train on 2 waves, test on the 3rd")
        st.dataframe(S["temporal"], hide_index=True)
    with b:
        st.subheader("As a screening rule")
        st.dataframe(S["operating_points"], hide_index=True)
        st.caption("To catch 80% of anemic women, flag anyone whose predicted Hb is below the cutoff + 0.57 g/dL.")
    with c3:
        st.subheader("Clients per round")
        st.dataframe(S["participation"], hide_index=True)
    st.subheader("Compared with other ways to screen without a lab test")
    st.dataframe(pd.DataFrame({
        "Method": ["Clinical signs of pallor (Bala et al. 2012, India)", "Hb colour scale, finger prick (Bala et al. 2012)",
                   "Smartphone photo of the eye (Wemyss et al. 2025, India)", "This model, 90% target",
                   "This model, 80% target"],
        "Women": [129, 129, 486, 1638, 1638], "Sensitivity": [0.911, 0.833, 0.896, 0.905, 0.800],
        "Specificity": [0.128, 0.333, 0.261, 0.288, 0.500]}), hide_index=True)
    st.caption("Different studies and populations, so not a head-to-head test. Risk fifths: the highest-risk fifth "
               "was 61% anemic, the lowest 15%. Adding 33,169 non-pregnant women as training data did not help (0.718). "
               "A low-cost finger light sensor tested at Puskesmas Jatiuwung, Tangerang (68 adults, public data) scored "
               "AUROC 0.47 alone and 0.64 with age and sex when tested on people left out of training.")
    s_perm = S["permutation"].null_auroc
    s_obs = s_main.loc["Centralized", "auroc"]
    st.subheader("Permutation test")
    fig, ax = plt.subplots(figsize=(6, 2.2))
    ax.hist(s_perm, bins=20, color="#bbbbbb"); ax.axvline(s_obs, color="#3b5b92", lw=2)
    ax.set_xlabel("AUROC with shuffled outcomes (100 shuffles); blue line = real data")
    st.pyplot(fig)
    st.caption(f"Best shuffled AUROC {s_perm.max():.3f}; real {s_obs:.3f}; "
               f"p = {(1 + (s_perm >= s_obs).sum()) / (1 + len(s_perm)):.3f}")

    st.subheader("Robustness checks")
    r1, r2 = st.columns(2)
    with r1:
        st.markdown("**Train on three regions, test on the fourth**")
        rt_path = DATA / "v2_region_transfer.csv"
        if rt_path.exists():
            rt = pd.read_csv(rt_path)
            show = pd.DataFrame({
                "Held-out region": rt.region, "Women": rt.n,
                "AUROC, usual CV": rt.within_auroc.round(3),
                "AUROC, region never seen": rt.transfer_central.round(3),
                "FedAvg, region never seen": rt.transfer_fedavg.round(3),
                "Pred. minus obs. Hb (g/dL)": rt.calib.round(2),
                "Sensitivity at the 80% cutoff from other regions": rt.sens_at_train80.round(2)})
            st.dataframe(show, hide_index=True)
            st.caption("The ranking carries over to a region the model never saw (loss 0.003 to 0.014), "
                       "but the cutoff should be set per site.")
        east_path = DATA / "v2_east_client.csv"
        if east_path.exists():
            st.markdown("**Eastern Indonesia (IFLS East 2012, 129 pregnant women, 51% anemic)**")
            ec = pd.read_csv(east_path)
            st.dataframe(pd.DataFrame({
                "Model": ec.model, "AUROC": ec.auroc.round(3),
                "Pred. minus obs. Hb (g/dL)": ec.calib.round(2),
                "Sensitivity at the IFLS 80% cutoff": ec.sens_at_ifls80.round(2),
                "Women flagged (%)": ec.flagged_pct.round(0)}), hide_index=True)
            st.caption("Trained on IFLS, the model ranks eastern women worse (0.62) and predicts their Hb 0.39 g/dL "
                       "too high. Joining FedAvg as a 13th client barely helps; a local shift fixes the bias, but "
                       "then about 90% of women are flagged, close to testing everyone.")
        else:
            st.info("The region-transfer result (v2_region_transfer.csv) is not in this data folder. "
                    "Build it with `python run_all.py --data real` (or run src/robustness/region_transfer.py), "
                    "then copy out/v2_region_transfer.csv into app/data/.")
    with r2:
        st.markdown("**Real federation and a non-convex model**")
        fl_path, nn_path = DATA / "v2_flower.csv", DATA / "v2_mlp_summary.csv"
        if fl_path.exists():
            fw = pd.read_csv(fl_path)
            q = st.columns(3)
            q[0].metric("Flower AUROC (13 processes)", f"{fw.flower.mean():.3f}")
            q[1].metric("Simulated FedAvg", f"{fw.simulated.mean():.3f}")
            q[2].metric("Largest Hb difference", f"{fw.max_abs_hb_flower_vs_sim.max():.0e} g/dL")
            st.caption(f"Flower 1.46: one server and 12 client processes over gRPC, 50 folds, "
                       f"median {fw.seconds.median():.0f} s per training run. Each client read only its own rows.")
        if nn_path.exists():
            nn = pd.read_csv(nn_path)
            st.dataframe(nn.rename(columns={"diff_vs_nn_central": "diff vs NN centralized"}), hide_index=True)
            st.caption("Small neural network (16 tanh units). FedAvg still matches with 5 local steps, loses a little "
                       "with 20, and training alone hurts it twice as much as it hurts ridge regression.")

with tab0b:
    st.markdown("One train/test split (80/20, grouped by woman). Each of the 12 clients trains a ridge model "
                "of Hb on its own rows; only weights go to the server. With privacy on, each client clips every "
                "woman's gradient and adds noise before sending (DP-FedAvg, delta = 1e-5).")
    c = st.columns(5)
    R = c[0].slider("Rounds", 5, 300, 100, key="s_r")
    E = c[1].select_slider("Local steps E", [1, 2, 5, 10, 20], 5, key="s_e")
    MU = c[2].select_slider("FedProx mu", [0.0, 0.01, 0.1, 1.0], 0.0, key="s_mu")
    K = c[3].select_slider("Clients per round", [3, 6, 9, 12], 12, key="s_k")
    EPS = c[4].selectbox("Privacy (epsilon)", ["off", 10, 3, 1], key="s_eps")
    if st.button("Train", key="s_go"):
        from sklearn.model_selection import GroupShuffleSplit
        from sklearn.linear_model import Ridge
        Xa = sdf[SFEATS].to_numpy(float); ya = sdf.anemia.to_numpy(); hba = sdf.us13.to_numpy(float)
        cuta = np.where(sdf.trimester == 2, 10.5, 11.0); cla = sdf.client.to_numpy()
        tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=7).split(Xa, ya, sdf.pid))
        Xtr, Xte, *_ = prep(Xa[tr], Xa[te])
        mu_y, sd_y = hba[tr].mean(), hba[tr].std()
        cen = roc_auc_score(ya[te], cuta[te] - Ridge(alpha=ALPHA).fit(Xtr, hba[tr]).predict(Xte))
        names = sorted(set(cla))
        cls = [(Xtr[cla[tr] == n], (hba[tr][cla[tr] == n] - mu_y) / sd_y) for n in names]
        rng = np.random.default_rng(0)
        sigma = 0.0 if EPS == "off" else dp_sigma(float(EPS), 1e-5, R * E)
        lr = 0.1 if EPS == "off" else 0.5
        w = np.zeros(Xtr.shape[1] + 1); sizes = np.array([len(c[1]) for c in cls], float); hist = []
        bar = st.progress(0.0)
        for r in range(R):
            pick = rng.choice(len(cls), size=K, replace=False)
            ws = []
            for i in pick:
                X, y = cls[i]
                wl = w.copy()
                for _ in range(E):
                    if EPS == "off":
                        g = reg_grad(wl, X, y, len(tr))
                    else:
                        e = X @ wl[1:] + wl[0] - y
                        G = np.hstack([e[:, None], X * e[:, None]])
                        G = G / np.maximum(np.linalg.norm(G, axis=1), 1.0)[:, None]
                        g = (G.sum(0) + rng.normal(0, sigma, len(wl))) / len(y)
                        g[1:] += ALPHA * wl[1:] / len(tr)
                    wl -= lr * (g + MU * (wl - w))
                ws.append(wl)
            w = np.average(ws, axis=0, weights=sizes[pick])
            pred = (Xte @ w[1:] + w[0]) * sd_y + mu_y
            hist.append(roc_auc_score(ya[te], cuta[te] - pred))
            bar.progress((r + 1) / R)
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.plot(range(1, R + 1), hist, label="Federated"); ax.axhline(cen, ls=":", color="k", label="Centralized")
        ax.set_xscale("log"); ax.set_xlabel("Round"); ax.set_ylabel("Test AUROC"); ax.legend()
        st.pyplot(fig)
        extra = "" if EPS == "off" else f" Noise multiplier {sigma:.1f} for epsilon = {EPS} over {R * E} steps."
        st.write(f"Final federated AUROC {hist[-1]:.3f}, centralized {cen:.3f}. "
                 f"Traffic: {K} clients x 2 x {len(w)} weights x 8 bytes = {K * 2 * len(w) * 8:,} bytes per round."
                 + extra)

with tab1:
    if not EARLY_OK:
        st.info(EARLY_MSG)
    else:
        c = st.columns(4)
        c[0].metric("Women", len(df))
        c[1].metric("Anemic", f"{df.anemia.sum()} ({df.anemia.mean():.1%})")
        c[2].metric("Mean Hb (g/dL)", f"{df.us13.mean():.1f}")
        c[3].metric("Clients (regions)", len(regions))
        st.markdown("Every woman has **one** Hb test, taken in the third trimester. Nobody has a first-visit "
                    "Hb as well, so the model only uses things that don't change during pregnancy and "
                    "are already known at the first visit.")
        reg = df.groupby("region").agg(women=("anemia", "size"), anemic=("anemia", "sum"))
        reg["prevalence %"] = (100 * reg.anemic / reg.women).round(1)
        st.dataframe(reg)
        st.markdown("**Mean of each predictor by anemia status**")
        st.dataframe(df.groupby("anemia")[FEATS].mean().round(2).rename(index={0: "Not anemic", 1: "Anemic"},
                     columns=LABELS))

with tab2:
    if not EARLY_OK:
        st.info(EARLY_MSG)
    else:
        order = ["Centralized", "FedAvg", "FedProx", "Local-only"]
        s = folds.groupby("method").agg(AUROC=("auroc", "mean"), SD=("auroc", "std"),
                                         Brier=("brier", "mean")).loc[order].round(3)
        st.dataframe(s)
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.boxplot([folds[folds.method == m].auroc for m in order])
        ax.set_xticks(range(1, len(order) + 1), order)
        ax.axhline(0.5, ls="--", color="red", lw=1)
        ax.set_ylabel("AUROC")
        st.pyplot(fig)
        piv = folds.pivot(index="fold", columns="method", values="auroc")
        d = piv["FedAvg"] - piv["Centralized"]
        st.markdown(f"FedAvg minus centralized AUROC per fold: mean **{d.mean():+.3f}** "
                    f"(95% of folds between {d.quantile(.025):+.3f} and {d.quantile(.975):+.3f}). "
                    "Federated training matches pooling the data. All methods sit near 0.5, so these "
                    "first-visit characteristics don't predict third-trimester anemia.")

with tab3:
    if not EARLY_OK:
        st.info(EARLY_MSG)
    else:
        st.markdown("Train FedAvg / FedProx on one train/test split and watch the global model each round, "
                    "next to a centralized model trained on the pooled rows.")
        c = st.columns(4)
        rounds = c[0].slider("Rounds", 10, 300, 100, 10)
        epochs = c[1].slider("Local steps per round", 1, 20, 5)
        mu = c[2].select_slider("FedProx mu (0 = FedAvg)", [0.0, 0.01, 0.1, 0.5, 1.0], 0.0)
        seed = c[3].number_input("Split seed", 0, 99, 0)
        if st.button("Train"):
            X, y, r = df[FEATS].to_numpy(float), df.anemia.to_numpy(), df.region.to_numpy()
            tr, te = next(StratifiedKFold(5, shuffle=True, random_state=int(seed)).split(X, y))
            Xtr, Xte, *_ = prep(X[tr], X[te])
            clients = [(Xtr[r[tr] == g], y[tr][r[tr] == g]) for g in regions]
            w, hist = fed_train(clients, len(tr), rounds, epochs, 0.1, mu, track=(Xte, y[te]))
            cen = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, y[tr])
            cen_auc = roc_auc_score(y[te], cen.predict_proba(Xte)[:, 1])
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.plot(range(1, rounds + 1), hist, label="Federated global model")
            ax.axhline(cen_auc, color="black", ls=":", label="Centralized")
            ax.axhline(0.5, color="red", ls="--", lw=1, label="Chance")
            ax.set_xlabel("Round"); ax.set_ylabel("Test AUROC"); ax.legend(fontsize=8)
            st.pyplot(fig)
            st.write(f"Final federated AUROC **{hist[-1]:.3f}**, centralized **{cen_auc:.3f}** "
                     f"on {len(te)} held-out women.")
            st.markdown("**Odds ratio per 1 SD (federated vs centralized)**")
            st.dataframe(pd.DataFrame({"Federated": np.exp(w[1:]), "Centralized": np.exp(cen.coef_[0])},
                                      index=[LABELS[f] for f in FEATS]).round(2))
            st.caption("Only model weights moved between regions in the federated run, never rows of patient data.")

with tab5:
    if not EARLY_OK:
        st.info(EARLY_MSG)
    else:
        st.markdown("Every pregnant woman in IFLS5 with an Hb test, in any trimester. Anemia uses the WHO 2024 "
                    "trimester cutoffs (Hb < 11.0 g/dL in the 1st and 3rd trimester, < 10.5 in the 2nd). "
                    "Predictors: age, gravida, height, urban, and the trimester.")
        c = st.columns(3)
        c[0].metric("Women", len(df_all))
        c[1].metric("Anemic", f"{df_all.anemia.sum()} ({df_all.anemia.mean():.1%})")
        c[2].metric("Clients (regions)", df_all.region.nunique())
        tri = df_all.groupby("trimester").agg(women=("anemia", "size"), anemic=("anemia", "sum"),
                                              mean_hb=("us13", "mean"))
        tri.index = [f"Trimester {int(t)}" for t in tri.index]
        tri["prevalence %"] = (100 * tri.anemic / tri.women).round(1)
        st.dataframe(tri.round(2))
        order = ["Centralized", "FedAvg", "FedProx", "Local-only", "Trimester only (centralized)"]
        s5 = folds_all.groupby("method").agg(AUROC=("auroc", "mean"), within_T1=("auroc_t1", "mean"),
                                             within_T2=("auroc_t2", "mean"), within_T3=("auroc_t3", "mean"),
                                             Brier=("brier", "mean")).loc[order].round(3)
        st.dataframe(s5)
        piv = folds_all.pivot(index="fold", columns="method", values="auroc")
        d = piv["FedAvg"] - piv["Centralized"]
        st.markdown(f"FedAvg minus centralized AUROC: mean **{d.mean():+.3f}** (95% of folds between "
                    f"{d.quantile(.025):+.3f} and {d.quantile(.975):+.3f}). With 3x more women, federated is "
                    "even closer to centralized. The overall AUROC comes from the trimester alone: within each "
                    "trimester the models are at chance.")

with tab6:
    if not EARLY_OK:
        st.info(EARLY_MSG)
    else:
        st.markdown("IFLS3 (2000) and IFLS4 (2007-08) added to IFLS5 (2014-15), built with the same rules. "
                    "Each wave x region pair is one federated client. Folds are grouped by woman, because a few "
                    "women were pregnant in more than one wave. IFLS2 (1997) has no gestational age for current "
                    "pregnancies and the IFLS1 (1993) release has no Hb, so they are not used.")
        order = ["Centralized", "FedAvg", "FedProx", "Local-only", "Trimester only (centralized)"]
        cohorts = [("IFLS4+5, 3rd trimester", len(df) + len(df_w4), 8, folds_c3),
                   ("IFLS4+5, all trimesters", len(df_all) + len(df_all_w4), 8, folds_call),
                   ("IFLS3+4+5, 3rd trimester", len(df) + len(df_w4) + len(df_w3), 12, folds_w3t),
                   ("IFLS3+4+5, all trimesters", len(df_all) + len(df_all_w4) + len(df_all_w3), 12, folds_w3a)]
        tbl = pd.DataFrame({f"{name} (n={n}, {k} clients)": f.groupby("method").auroc.mean().reindex(order)
                            for name, n, k, f in cohorts}).round(3).T
        st.markdown("**Mean AUROC over 50 folds**")
        st.dataframe(tbl)
        rows = []
        for name, n, k, f in cohorts:
            piv = f.pivot(index="fold", columns="method", values="auroc")
            d = piv["FedAvg"] - piv["Centralized"]
            rows.append({"cohort": name, "FedAvg - centralized (mean)": round(d.mean(), 3),
                         "2.5%": round(d.quantile(.025), 3), "97.5%": round(d.quantile(.975), 3)})
        st.dataframe(pd.DataFrame(rows).set_index("cohort"))
        obs = folds_w3t[folds_w3t.method == "Centralized"].auroc.mean()
        p = (1 + (perm.null_auroc >= obs).sum()) / (1 + len(perm))
        st.markdown(f"**Three waves, 3rd trimester:** a weak signal appears (AUROC {obs:.3f}). When the anemia "
                    f"labels are shuffled within each wave, {int((perm.null_auroc >= obs).sum())} of {len(perm)} "
                    f"shuffles reach it (p = {p:.2f}). It comes from gravida, first-trimester visits and age.")
        fig, ax = plt.subplots(figsize=(6, 2.6))
        ax.hist(perm.null_auroc, bins=25, color="#9a9a9a")
        ax.axvline(obs, color="#b23a3a", lw=2, label=f"observed {obs:.3f}")
        ax.set_xlabel("Mean AUROC with shuffled labels"); ax.legend(fontsize=8)
        st.pyplot(fig)
        clients = pd.concat([df_w3.assign(wave="IFLS3"), df_w4.assign(wave="IFLS4"), df.assign(wave="IFLS5")])
        cl = clients.groupby(["wave", "region"]).agg(women=("anemia", "size"), anemic=("anemia", "sum"))
        cl["prevalence %"] = (100 * cl.anemic / cl.women).round(1)
        st.markdown("**Third-trimester clients**")
        st.dataframe(cl)

with tab4:
    st.info("The screening portal is the first page in the sidebar: Puskesmas staff log in with their "
            "city to upload registers, see whom to test first and report results; engineers log in to check and "
            "retrain the model.")
    if not (DATA / "puskesmas_audit.csv").exists():
        st.info("The register audit table (puskesmas_audit.csv) is not in this data folder.")
    else:
        audit = pd.read_csv(DATA / "puskesmas_audit.csv")
        st.markdown("Antenatal registers from Puskesmas Baja, Kota Tangerang (2024-2026).")
        st.dataframe(audit.set_index("year"))
        rate = audit.unique_anemia.sum() / audit.unique_hb_tested.sum()
        st.markdown(f"- Hb is stored only as a category, never as a number, and has **no test date**.\n"
                    f"- **{audit.exact_duplicates.sum()}** rows are exact copies of another row.\n"
                    f"- After removing duplicates, **{rate:.1%}** of tested women are recorded as anemic, "
                    "against 27.7% nationally (SKI 2023).\n\n"
                    "Without a date we can't tell which trimester a result came from, so these registers "
                    "couldn't be used to train a third-trimester model.")
