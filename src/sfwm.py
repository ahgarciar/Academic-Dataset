"""Supervised Feature-Weighted Metric (SFWM).

This module implements a supervised feature-weighted distance representation
optimized with a Harmony Search procedure.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist


@dataclass
class SFWMConfig:
    """Configuration for Harmony Search optimization."""

    n_harmonies: int = 20
    iterations: int = 100
    hmcr: float = 0.9
    par: float = 0.3
    bw: float = 0.2
    seed: int = 42


def representation_fitness(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Evaluate feature weights using a class-separability objective.

    The objective rewards large inter-class centroid separation and penalizes
    large intra-class dispersion after feature reweighting.
    """

    Xw = X * w
    classes = np.unique(y)
    centroids = []
    intra = []

    for cls in classes:
        Xc = Xw[y == cls]
        centroid = np.mean(Xc, axis=0)
        centroids.append(centroid)
        intra.append(np.mean(np.linalg.norm(Xc - centroid, axis=1)))

    centroids = np.asarray(centroids)
    inter = np.mean(cdist(centroids, centroids))

    return float(inter - np.mean(intra))


def harmony_search(X: np.ndarray, y: np.ndarray, config: SFWMConfig | None = None) -> tuple[np.ndarray, float]:
    """Optimize the SFWM feature-weight vector using Harmony Search."""

    if config is None:
        config = SFWMConfig()

    rng = np.random.default_rng(config.seed)
    random.seed(config.seed)

    n_features = X.shape[1]
    harmony_memory = rng.random((config.n_harmonies, n_features))
    fitness = np.asarray([representation_fitness(X, y, w) for w in harmony_memory])

    for _ in range(config.iterations):
        new_w = np.zeros(n_features)

        for j in range(n_features):
            if random.random() < config.hmcr:
                idx = random.randint(0, config.n_harmonies - 1)
                new_w[j] = harmony_memory[idx, j]

                if random.random() < config.par:
                    new_w[j] += config.bw * (random.random() - 0.5)
            else:
                new_w[j] = random.random()

        new_w = np.clip(new_w, 0.0, 1.0)
        new_fit = representation_fitness(X, y, new_w)
        worst = int(np.argmin(fitness))

        if new_fit > fitness[worst]:
            harmony_memory[worst] = new_w
            fitness[worst] = new_fit

    best = int(np.argmax(fitness))
    return harmony_memory[best], float(fitness[best])


def transform_with_weights(X: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Apply the learned SFWM feature weights to a data matrix."""

    return X * weights
