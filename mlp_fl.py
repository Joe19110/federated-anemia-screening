"""Small neural network (one hidden layer, tanh) on Hb, trained centrally, with FedAvg/FedProx, or per client.

Global objective: mean over women of 0.5*(predicted - observed)^2 + 0.5*lam*||weights||^2.
Each client minimizes its own share; FedAvg averages client weights by size. Unlike ridge, this
objective is non-convex, so FedAvg is not guaranteed to reach the centralized solution.
"""
import numpy as np


def init(p, h, rng):
    return {"W1": rng.normal(0, 1 / np.sqrt(p), (p, h)), "b1": np.zeros(h),
            "w2": rng.normal(0, 1 / np.sqrt(h), h), "b2": np.zeros(1)}


def forward(P, X):
    H = np.tanh(X @ P["W1"] + P["b1"])
    return H, H @ P["w2"] + P["b2"][0]


def grads(P, X, y, lam):
    H, yh = forward(P, X)
    e = (yh - y) / len(y)
    g = {"w2": H.T @ e + lam * P["w2"], "b2": np.array([e.sum()])}
    dH = np.outer(e, P["w2"]) * (1 - H ** 2)
    g["W1"] = X.T @ dH + lam * P["W1"]
    g["b1"] = dH.sum(0)
    return g


CLIP = 1.0   # gradient-norm clipping, the same for every method (keeps tiny clients from diverging)


def step(P, g, lr, mu=0.0, anchor=None):
    norm = np.sqrt(sum(float((v ** 2).sum()) for v in g.values()))
    if norm > CLIP:
        g = {k: v * (CLIP / norm) for k, v in g.items()}
    for k in P:
        P[k] = P[k] - lr * (g[k] + (mu * (P[k] - anchor[k]) if mu else 0.0))


def central(X, y, h, lam, lr, steps, rng):
    P = init(X.shape[1], h, rng)
    for _ in range(steps):
        step(P, grads(P, X, y, lam), lr)
    return P


def federated(clients, h, lam, lr, rounds, epochs, rng, mu=0.0):
    P = init(clients[0][0].shape[1], h, rng)
    n = np.array([len(c[1]) for c in clients], float)
    for _ in range(rounds):
        locs = []
        for X, y in clients:
            L = {k: v.copy() for k, v in P.items()}
            for _ in range(epochs):
                step(L, grads(L, X, y, lam), lr, mu, P)
            locs.append(L)
        P = {k: sum(L[k] * w for L, w in zip(locs, n)) / n.sum() for k in P}
    return P


def predict(P, X):
    return forward(P, X)[1]
