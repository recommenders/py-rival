"""Three tiny baselines used by the examples.

The library itself never trains models. In real use, recommendations come from
LensKit, RecBole, Elliot, RecPack, your own code, or a file written by a system
in any language.
"""

import numpy as np
import pandas as pd


def _matrix(train):
    users = pd.Index(np.sort(train.user.unique()))
    items = pd.Index(np.sort(train.item.unique()))
    m = np.zeros((len(users), len(items)))
    m[users.get_indexer(train.user), items.get_indexer(train.item)] = 1.0
    return m, users, items


def _top_n(scores, users, items, seen, n):
    scores = scores.copy()
    scores[seen > 0] = -np.inf  # never recommend training items
    top = np.argsort(-scores, axis=1, kind="stable")[:, :n]
    rows = np.repeat(np.arange(len(users)), n)
    cols = top.ravel()
    s = scores[rows, cols]
    keep = np.isfinite(s)
    return pd.DataFrame({"user": users[rows[keep]], "item": items[cols[keep]], "score": s[keep]})


def most_popular(train, n=100):
    m, users, items = _matrix(train)
    scores = np.tile(m.sum(axis=0), (len(users), 1))
    return _top_n(scores, users, items, m, n)


def item_knn(train, n=100, k=50):
    m, users, items = _matrix(train)
    norms = np.linalg.norm(m, axis=0)
    sim = (m.T @ m) / np.outer(norms, norms).clip(min=1e-12)
    np.fill_diagonal(sim, 0)
    # keep the k nearest neighbours per item
    if k < sim.shape[0]:
        drop = np.argsort(sim, axis=0)[:-k, :]
        np.put_along_axis(sim, drop, 0.0, axis=0)
    return _top_n(m @ sim, users, items, m, n)


def random_recs(train, n=100, seed=0):
    m, users, items = _matrix(train)
    scores = np.random.default_rng(seed).random(m.shape)
    return _top_n(scores, users, items, m, n)
