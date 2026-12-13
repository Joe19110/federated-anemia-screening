"""Shared federated-learning functions (same as in run_models.py)."""
import numpy as np

L2 = 1.0


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def grad(w, X, y, n_total):
    p = sigmoid(X @ w[1:] + w[0])
    e = p - y
    g = np.empty_like(w)
    g[0] = e.sum()
    g[1:] = X.T @ e + L2 * w[1:] * (len(y) / n_total)
    return g / len(y)


def local_train(w0, X, y, n_total, epochs, lr, mu=0.0):
    w = w0.copy()
    for _ in range(epochs):
        w -= lr * (grad(w, X, y, n_total) + mu * (w - w0))
    return w


def federated(clients, n_total, rounds=200, epochs=5, lr=0.1, mu=0.0, callback=None):
    w = np.zeros(clients[0][0].shape[1] + 1)
    sizes = np.array([len(c[1]) for c in clients], float)
    for r in range(rounds):
        ws = [local_train(w, X, y, n_total, epochs, lr, mu) for X, y in clients]
        w = np.average(ws, axis=0, weights=sizes)
        if callback is not None:
            callback(r + 1, w)
    return w


def predict(w, X):
    return sigmoid(X @ w[1:] + w[0])


def prep(Xtr, Xte):
    med = np.nanmedian(Xtr, axis=0)
    Xtr = np.where(np.isnan(Xtr), med, Xtr)
    Xte = np.where(np.isnan(Xte), med, Xte)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    return (Xtr - mu) / sd, (Xte - mu) / sd
