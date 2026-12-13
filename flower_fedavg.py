"""Real federated run with Flower: one server process and one process per client, talking over gRPC.

Each client process reads only its own file of training rows. Round 1 shares per-feature counts, sums and
sums of squares, so the server can set the scaling (mean imputation, then standardizing) without seeing
any record. Rounds 2-201 run FedAvg on the ridge objective: 5 full-batch gradient steps per client, learning
rate 0.1, weights averaged by client size (the same algorithm as fl_reg.federated).

Usage:
  python flower_fedavg.py run <out dir> <lib dir> [n_repeats]     # harness: folds, processes, results
  (the harness starts itself again in "server" and "client" mode)
Writes out/v2_flower.csv
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")
os.environ["FLWR_TELEMETRY_ENABLED"] = "0"   # Flower sends usage telemetry unless this is off
ALPHA, ROUNDS, EPOCHS, LR = 10.0, 200, 5, 0.1


def run_server(port, n_clients, out_file):
    import flwr as fl
    from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

    class Strategy(fl.server.strategy.FedAvg):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.stats = None
            self.w = None
            self.bytes_down = 0

        def aggregate_fit(self, server_round, results, failures):
            if failures:
                raise RuntimeError(f"{len(failures)} client failures")
            arrs = [(parameters_to_ndarrays(r.parameters), r.num_examples) for _, r in results]
            self.bytes_down += sum(sum(a.nbytes for a in p) for p, _ in arrs)
            if server_round == 1:                       # feature statistics from client totals
                C = sum(p[0] for p, _ in arrs)
                S = sum(p[1] for p, _ in arrs)
                SS = sum(p[2] for p, _ in arrs)
                N = float(sum(p[3][0] for p, _ in arrs))
                m = S / C
                var = (SS - 2 * m * S + C * m ** 2) / N
                sd = np.sqrt(np.maximum(var, 0))
                sd[sd == 0] = 1.0
                self.stats = (m, sd, np.array([N]))
                self.w = np.zeros(len(m) + 1)
            else:
                ws = np.array([p[0] for p, _ in arrs])
                n = np.array([k for _, k in arrs], float)
                self.w = (ws * n[:, None]).sum(0) / n.sum()
            return ndarrays_to_parameters([self.w, *self.stats]), {}

    strat = Strategy(fraction_fit=1.0, fraction_evaluate=0.0, min_fit_clients=n_clients,
                     min_evaluate_clients=0, min_available_clients=n_clients,
                     initial_parameters=ndarrays_to_parameters([np.zeros(1)]),
                     on_fit_config_fn=lambda r: {"phase": "stats" if r == 1 else "train"})
    t0 = time.time()
    fl.server.start_server(server_address=f"127.0.0.1:{port}",
                           config=fl.server.ServerConfig(num_rounds=ROUNDS + 1), strategy=strat)
    json.dump({"w": strat.w.tolist(), "mean": strat.stats[0].tolist(), "sd": strat.stats[1].tolist(),
               "seconds": time.time() - t0, "bytes_from_clients": strat.bytes_down},
              open(out_file, "w"))


def run_client(port, data_file, lib):
    import flwr as fl
    sys.path.insert(0, lib)
    import fl_reg as F
    D = np.load(data_file)
    Xraw, y = D["X"], D["y"]

    class Client(fl.client.NumPyClient):
        def fit(self, parameters, config):
            if config["phase"] == "stats":
                ok = ~np.isnan(Xraw)
                Xz = np.where(ok, Xraw, 0.0)
                return [ok.sum(0).astype(float), Xz.sum(0), (Xz ** 2).sum(0),
                        np.array([float(len(y))])], len(y), {}
            w, m, sd, N = parameters
            X = (np.where(np.isnan(Xraw), m, Xraw) - m) / sd
            wl = w.copy()
            for _ in range(EPOCHS):
                wl -= LR * F.grad(wl, X, y, N[0], ALPHA)
            return [wl], len(y), {}

        def evaluate(self, parameters, config):
            return 0.0, len(y), {}

    for attempt in range(60):                    # wait for the server to come up
        try:
            fl.client.start_client(server_address=f"127.0.0.1:{port}", client=Client().to_client())
            return
        except Exception:
            time.sleep(0.5)
    raise SystemExit("client could not reach the server")


def harness(out, lib, n_rep):
    import pandas as pd
    from sklearn.linear_model import Ridge
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    sys.path.insert(0, lib)
    import fl_reg as F
    d = pd.read_csv(f"{out}/screening_cohort_plus.csv")
    GA = ["tri2", "tri3", "ga", "ga2"]
    FULL = GA + ["age", "gravida", "height", "urban", "weight", "bmi", "sbp", "dbp", "pulse", "iron", "iron_n",
                 "any_anc", "education", "n_symptoms", "self_health", "days_bed", "reg_Sumatra",
                 "reg_Bali-NusaTenggara", "reg_Kalimantan-Sulawesi-East", "prior_hb", "prior_hb_missing"]
    X = d[FULL].to_numpy(float)
    hb = d.us13.to_numpy(float)
    y = d.anemia.to_numpy()
    cut = np.where(d.trimester == 2, 10.5, 11.0)
    cl = d.client.to_numpy()
    CL = sorted(set(cl))
    me = os.path.abspath(__file__)
    rows = []
    fold = 0
<<<<<<< HEAD
    splits = [sp for rep in range(n_rep)
              for sp in StratifiedGroupKFold(5, shuffle=True, random_state=42 + rep).split(d, y, d.pid)]
    if os.environ.get("FL_QUICK") == "1":   # run_all.py --quick: two folds are enough to show it works
        splits = splits[:2]
    for _ in [0]:
        for tr, te in splits:
=======
    for rep in range(n_rep):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42 + rep).split(d, y, d.pid):
>>>>>>> 41af75e5f5fcdcdbc783532f6c35b445947686db
            tmp = tempfile.mkdtemp()
            files = []
            for c in CL:
                m = cl[tr] == c
                f = os.path.join(tmp, f"client_{len(files):02d}.npz")
                np.savez(f, X=X[tr][m], y=hb[tr][m])
                files.append(f)
            port = 18080 + fold
            res_file = os.path.join(tmp, "server.json")
            srv = subprocess.Popen([sys.executable, me, "server", str(port), str(len(CL)), res_file],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(2)
            cls_p = [subprocess.Popen([sys.executable, me, "client", str(port), f, lib],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for f in files]
            srv.wait(timeout=1800)
            for p in cls_p:
                p.wait(timeout=60)
            R = json.load(open(res_file))
            w, mu, sd = np.array(R["w"]), np.array(R["mean"]), np.array(R["sd"])
            Xte = (np.where(np.isnan(X[te]), mu, X[te]) - mu) / sd
            p_flower = F.predict(w, Xte)
            # same preprocessing, in one process: simulated FedAvg and centralized ridge
            Xtr = (np.where(np.isnan(X[tr]), mu, X[tr]) - mu) / sd
            cls = [(Xtr[cl[tr] == c], hb[tr][cl[tr] == c]) for c in CL]
            p_sim = F.predict(F.federated(cls, len(tr), ALPHA), Xte)
            p_cen = Ridge(alpha=ALPHA).fit(Xtr, hb[tr]).predict(Xte)
            a = lambda p: roc_auc_score(y[te], cut[te] - p)  # noqa: E731
            rows.append(dict(fold=fold, flower=a(p_flower), simulated=a(p_sim), centralized=a(p_cen),
                             max_abs_hb_flower_vs_sim=np.abs(p_flower - p_sim).max(),
                             max_abs_hb_flower_vs_central=np.abs(p_flower - p_cen).max(),
                             seconds=R["seconds"], kb_from_clients=R["bytes_from_clients"] / 1024,
                             processes=len(CL) + 1))
            print(rows[-1], flush=True)
            fold += 1
    res = pd.DataFrame(rows)
    res.to_csv(f"{out}/v2_flower.csv", index=False)
    print(res.mean(numeric_only=True).round(5).to_string())


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "server":
        run_server(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif mode == "client":
        run_client(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    else:
        harness(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 1)
