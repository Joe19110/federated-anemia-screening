"""Federated ridge regression on Hb: plain FedAvg/FedProx and DP-FedAvg (record-level, Gaussian mechanism).

Objective, pooled over all clients: (1/2n) sum (y - Xw)^2 + (alpha/2n) ||w||^2  (same as sklearn Ridge).
"""
import numpy as np


def grad(w, X, y, n_total, alpha):
    e = X @ w[1:] + w[0] - y
    g = np.empty_like(w)
    g[0] = e.sum()
    g[1:] = X.T @ e + alpha * w[1:] * (len(y) / n_total)
    return g / len(y)


def federated(clients, n_total, alpha=10.0, rounds=200, epochs=5, lr=0.1, mu=0.0, k=None, rng=None,
              callback=None):
    """FedAvg (mu=0) or FedProx (mu>0). k = clients sampled per round (None = all)."""
    w = np.zeros(clients[0][0].shape[1] + 1)
    sizes = np.array([len(c[1]) for c in clients], float)
    for r in range(rounds):
        pick = np.arange(len(clients)) if k is None else rng.choice(len(clients), size=k, replace=False)
        ws = []
        for i in pick:
            X, y = clients[i]
            wl = w.copy()
            for _ in range(epochs):
                wl -= lr * (grad(wl, X, y, n_total, alpha) + mu * (wl - w))
            ws.append(wl)
        w = np.average(ws, axis=0, weights=sizes[pick])
        if callback is not None:
            callback(r + 1, w)
    return w


def sigma_for_eps(eps, delta, steps):
    """Noise multiplier for the Gaussian mechanism repeated `steps` times (zCDP accounting).
    rho = steps / (2 sigma^2); eps = rho + 2 sqrt(rho log(1/delta))."""
    L = np.log(1 / delta)
    x = -np.sqrt(L) + np.sqrt(L + eps)          # x = sqrt(rho)
    rho = x ** 2
    return np.sqrt(steps / (2 * rho))


def dp_federated(clients, alpha, eps, delta, rng, rounds=50, epochs=1, lr=0.5, clip=1.0, y_scale=1.0):
    """DP-FedAvg: each client clips every woman's gradient to norm `clip`, sums, adds Gaussian noise
    N(0, (sigma*clip)^2) and divides by its size. Each woman is in one client, so the guarantee is
    record-level (eps, delta)-DP for every woman (parallel composition). y should be standardized."""
    steps = rounds * epochs
    sigma = sigma_for_eps(eps, delta, steps) if np.isfinite(eps) else 0.0
    d = clients[0][0].shape[1] + 1
    w = np.zeros(d)
    n_total = sum(len(c[1]) for c in clients)
    sizes = np.array([len(c[1]) for c in clients], float)
    for _ in range(rounds):
        ws = []
        for X, y in clients:
            wl = w.copy()
            for _ in range(epochs):
                e = X @ wl[1:] + wl[0] - y
                G = np.hstack([e[:, None], X * e[:, None]])            # per-example gradients
                nrm = np.maximum(np.linalg.norm(G, axis=1) / clip, 1.0)
                s = (G / nrm[:, None]).sum(0) + rng.normal(0, sigma * clip, d)
                s[1:] += alpha * wl[1:] * (len(y) / n_total)
                wl -= lr * s / len(y)
            ws.append(wl)
        w = np.average(ws, axis=0, weights=sizes)
    return w, sigma


def predict(w, X):
    return X @ w[1:] + w[0]
