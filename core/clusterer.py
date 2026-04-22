"""
Clustering layer.

Provides:
  - ``Clusterer``         – abstract base class
  - ``KMeansClusterer``   – outlier-aware K-Means implementation
  - ``HDBSCANClusterer``  – hierarchical density-based clustering (sklearn ≥ 1.3)
"""
from abc import ABC, abstractmethod
from typing import List, Optional, Union

import numpy as np
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.ensemble import IsolationForest

from models.cluster_result import ClusterResult
from models.data_point import DataPoint


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------

class Clusterer(ABC):
    """
    Contract for all clustering algorithms.

    Subclasses receive a list of :class:`~models.data_point.DataPoint`
    objects and a selection of feature names, then return a
    :class:`~models.cluster_result.ClusterResult`.
    """

    @abstractmethod
    def fit(
        self,
        data_points: List[DataPoint],
        feature_names: List[str],
    ) -> ClusterResult:
        """
        Fit a cluster model using the values of *feature_names* from each
        element of *data_points*.

        Implementations should label outliers with ``-1`` in the returned
        labels array.
        """

    @property
    def param_summary(self) -> str:
        """Short human-readable description of the current parameters."""
        return ""


# ---------------------------------------------------------------------------
# Outlier-aware K-Means
# ---------------------------------------------------------------------------

class KMeansClusterer(Clusterer):
    """
    Two-stage pipeline: IsolationForest detects outliers, then K-Means
    clusters the clean inlier set.

    **Why IsolationForest instead of centroid-distance thresholding?**

    Distance thresholding fails when outliers form a tight group: K-Means
    simply places one of its K centroids *on* the outlier cluster, making
    those outliers appear to have near-zero centroid distance (i.e. look
    like perfect inliers).  IsolationForest avoids this because it detects
    anomalies via isolation depth in random trees — statistically
    anomalous points are isolated quickly regardless of whether they happen
    to cluster together.

    **Algorithm**

    1. Run :class:`IsolationForest` on the selected feature subset to
       score every point.  Points with ``predict() == -1`` are outliers.
    2. Re-fit :class:`KMeans` on inliers only.
    3. Return a :class:`ClusterResult` with outliers labelled ``-1``.

    Parameters
    ----------
    n_clusters : int
        Number of clusters (default 3).
    contamination : float or ``'auto'``
        Expected fraction of outliers, passed directly to
        :class:`~sklearn.ensemble.IsolationForest`.
        Use ``'auto'`` to let the algorithm decide, or supply a float
        such as ``0.10`` when the expected rate is known (default 0.12).
    random_state : int
        Seed for reproducibility (default 42).
    """

    def __init__(
        self,
        n_clusters: int = 3,
        contamination: Union[float, str] = 0.12,
        random_state: int = 42,
    ) -> None:
        self.n_clusters = n_clusters
        self.contamination = contamination
        self.random_state = random_state

    @property
    def param_summary(self) -> str:
        return f"k = {self.n_clusters}"

    def fit(
        self,
        data_points: List[DataPoint],
        feature_names: List[str],
    ) -> ClusterResult:
        X = np.array([dp.feature_vector(feature_names) for dp in data_points])
        n = len(X)

        if n < self.n_clusters:
            raise ValueError(
                f"Need at least {self.n_clusters} data points to form "
                f"{self.n_clusters} clusters (got {n})."
            )

        # ----------------------------------------------------------------
        # Stage 1 — outlier detection via IsolationForest
        #
        # IsolationForest is immune to the "tight outlier cluster" trap:
        # it scores points by how quickly they can be isolated in random
        # trees, so a dense group of extreme points is still flagged as
        # anomalous because each tree reaches it via short paths.
        # ----------------------------------------------------------------
        iso = IsolationForest(
            contamination=self.contamination,
            n_estimators=200,
            random_state=self.random_state,
        )
        # predict returns  1 = inlier,  -1 = outlier
        iso_labels = iso.fit_predict(X)
        inlier_mask = iso_labels == 1

        # Safety: ensure enough inliers remain to form clusters
        if inlier_mask.sum() < self.n_clusters:
            inlier_mask = np.ones(n, dtype=bool)

        # ----------------------------------------------------------------
        # Stage 2 — K-Means on the clean inlier set
        # ----------------------------------------------------------------
        model = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10,
        )
        model.fit(X[inlier_mask])

        # ----------------------------------------------------------------
        # Stage 3 — assemble final label array  (-1 = outlier)
        # ----------------------------------------------------------------
        labels = np.full(n, -1, dtype=int)
        labels[inlier_mask] = model.labels_

        return ClusterResult(
            model=model,
            labels=labels,
            feature_names=feature_names,
            n_clusters=self.n_clusters,
        )


# ---------------------------------------------------------------------------
# HDBSCAN
# ---------------------------------------------------------------------------

class HDBSCANClusterer(Clusterer):
    """
    Hierarchical Density-Based Spatial Clustering of Applications with Noise.

    HDBSCAN extends DBSCAN by building a full cluster hierarchy and then
    extracting the most persistent (stable) clusters from it.  Key advantages
    over plain DBSCAN:

    * **No ε to tune** — the algorithm adapts to varying local densities, so
      there is no fixed neighbourhood radius to calibrate.
    * **Single main parameter** — *min_cluster_size* controls the granularity
      of the result; larger values yield fewer, broader clusters.
    * **More stable results** — the hierarchy-based extraction is less
      sensitive to small perturbations in the data than DBSCAN's flat density
      cut.

    Low-density points that do not belong to any stable cluster are labelled
    ``-1`` (outliers) automatically — no separate IsolationForest pass is
    needed.

    Parameters
    ----------
    min_cluster_size : int
        Minimum number of points for a group to be considered a cluster.
        Larger values → fewer, broader clusters (default 5).
    min_samples : int
        Controls how conservative outlier labelling is.  Smaller values
        cause fewer points to be marked as outliers.  Defaults to
        *min_cluster_size* when not specified (default 3).

    Requires sklearn ≥ 1.3.
    """

    def __init__(
        self,
        min_cluster_size: int = 5,
        min_samples: int = 3,
    ) -> None:
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples

    @property
    def param_summary(self) -> str:
        return (
            f"min_cluster_size = {self.min_cluster_size},  "
            f"min_samples = {self.min_samples}"
        )

    def fit(
        self,
        data_points: List[DataPoint],
        feature_names: List[str],
    ) -> ClusterResult:
        X = np.array([dp.feature_vector(feature_names) for dp in data_points])

        model = HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
        )
        labels = model.fit_predict(X).astype(int)

        n_clusters = int(len(set(labels) - {-1}))

        if n_clusters == 0:
            raise ValueError(
                f"HDBSCAN found no clusters with "
                f"min_cluster_size={self.min_cluster_size} and "
                f"min_samples={self.min_samples}.\n"
                "Try decreasing min_cluster_size or min_samples."
            )

        return ClusterResult(
            model=model,
            labels=labels,
            feature_names=feature_names,
            n_clusters=n_clusters,
        )
