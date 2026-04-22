"""Data model for the result of a clustering run."""
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ClusterResult:
    """
    Stores everything produced by a single clustering run.

    Attributes
    ----------
    model : Any
        A fitted scikit-learn estimator (e.g. KMeans).  Kept opaque so
        the model layer stays independent of the UI.
    labels : np.ndarray
        Per-sample cluster index, shape ``(n_samples,)``.
    feature_names : list[str]
        The three feature names that were fed to the model.
    n_clusters : int
        Number of clusters requested.
    """

    model: Any
    labels: np.ndarray
    feature_names: list[str]
    n_clusters: int
