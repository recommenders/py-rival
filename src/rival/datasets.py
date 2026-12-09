"""Small data helpers: a synthetic rating generator and a MovieLens loader."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["user", "item", "rating", "timestamp"]


def synthetic(
    n_users: int = 300,
    n_items: int = 500,
    mean_interactions: int = 40,
    *,
    n_factors: int = 4,
    popularity_skew: float = 1.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Generate synthetic ratings with popularity bias and latent taste structure.

    Useful for examples and tests; not a substitute for real data.

    Parameters
    ----------
    n_users, n_items:
        Size of the data set.
    mean_interactions:
        Mean number of interactions per user (Poisson, at least 5).
    n_factors:
        Dimensionality of the latent taste space.
    popularity_skew:
        Exponent of the Zipf-like item popularity.
    seed:
        Random seed.

    Returns
    -------
    pandas.DataFrame
        Columns ``user``, ``item``, ``rating`` (1-5) and ``timestamp``.
    """
    rng = np.random.default_rng(seed)
    user_factors = rng.normal(size=(n_users, n_factors))
    item_factors = rng.normal(size=(n_items, n_factors))
    popularity = 1.0 / np.arange(1, n_items + 1) ** popularity_skew
    popularity = popularity[rng.permutation(n_items)]
    frames = []
    clock = 0
    for user in range(n_users):
        n = min(max(5, int(rng.poisson(mean_interactions))), n_items)
        affinity = item_factors @ user_factors[user] / np.sqrt(n_factors)
        logits = np.log(popularity) + affinity
        p = np.exp(logits - logits.max())
        items = rng.choice(n_items, size=n, replace=False, p=p / p.sum())
        noise = rng.normal(scale=0.7, size=n)
        ratings = np.clip(np.rint(3.2 + 1.1 * affinity[items] + noise), 1, 5)
        times = clock + np.cumsum(rng.integers(1, 1000, size=n))
        clock = int(times[-1] // 3)  # users overlap in time
        frames.append(
            pd.DataFrame({"user": user, "item": items, "rating": ratings, "timestamp": times})
        )
    return pd.concat(frames, ignore_index=True)


def load_movielens(path: str | os.PathLike[str]) -> pd.DataFrame:
    """Load a local MovieLens ratings file.

    Supports ``u.data`` (100K), ``ratings.dat`` (1M, 10M) and ``ratings.csv``
    (20M, 25M, latest). Nothing is downloaded; point this at a copy you
    already have, or at the folder that contains it.

    Returns
    -------
    pandas.DataFrame
        Columns ``user``, ``item``, ``rating`` and ``timestamp``.
    """
    path = Path(path).expanduser()
    if path.is_dir():
        for name in ("u.data", "ratings.dat", "ratings.csv"):
            if (path / name).exists():
                path = path / name
                break
        else:
            raise FileNotFoundError(f"no MovieLens ratings file in {path}")
    if path.name == "u.data":
        df = pd.read_csv(path, sep="\t", names=COLUMNS)
    elif path.suffix == ".dat":
        df = pd.read_csv(path, sep="::", names=COLUMNS, engine="python")
    else:
        df = pd.read_csv(path).rename(columns={"userId": "user", "movieId": "item"})
    return df[COLUMNS]
