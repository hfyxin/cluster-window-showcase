"""
Feature extraction layer.

Provides:
  - ``FeatureExtractor``       – abstract base class
  - ``DummyFeatureExtractor``  – synthetic implementation for demo / development
  - ``CSVLoader``              – loads data points from a user-supplied CSV file
"""
import csv
import os
import time
from abc import ABC, abstractmethod
from typing import List

import numpy as np

from models.data_point import DataPoint, FEATURE_NAMES


# ---------------------------------------------------------------------------
# Cluster centres: constrained to [0.35, 0.65] in every feature
# ---------------------------------------------------------------------------
# Keeping centres in this mid-range guarantees that ANY extreme-corner
# outlier (values near 0 or 1) is always far from every cluster regardless
# of which three features the user picks for the projection.

_CLUSTER_CENTRES = np.array([
    # Cluster A — tends low-mod / high-mod alternating
    [0.38, 0.62, 0.42, 0.65, 0.37, 0.60, 0.40, 0.63, 0.36, 0.61],
    # Cluster B — mirror of A (high-mod / low-mod alternating)
    [0.62, 0.38, 0.58, 0.35, 0.63, 0.40, 0.60, 0.37, 0.64, 0.39],
    # Cluster C — centred with moderate variation
    [0.50, 0.52, 0.55, 0.48, 0.53, 0.47, 0.51, 0.54, 0.46, 0.52],
], dtype=float)


# ---------------------------------------------------------------------------
# Outlier corners: extreme positions in [0, 0.06] or [0.94, 1.0]
# ---------------------------------------------------------------------------
# All values are at the extremes of [0,1]^10, so in any 3-feature
# projection the minimum distance from an outlier to the nearest cluster
# centre is ≥ 0.29√3 ≈ 0.50 — always well above the detection threshold.

_OUTLIER_CORNERS = np.array([
    [0.03, 0.04, 0.03, 0.04, 0.03, 0.04, 0.03, 0.04, 0.03, 0.04],   # all near 0
    [0.96, 0.95, 0.96, 0.95, 0.96, 0.95, 0.96, 0.95, 0.96, 0.95],   # all near 1
    [0.03, 0.96, 0.03, 0.96, 0.03, 0.96, 0.03, 0.96, 0.03, 0.96],   # alternating 0/1
    [0.96, 0.03, 0.96, 0.03, 0.96, 0.03, 0.96, 0.03, 0.96, 0.03],   # alternating 1/0
], dtype=float)

# Files whose base name begins with this prefix are treated as outliers.
OUTLIER_FILENAME_PREFIX = "outlier_"


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------

class FeatureExtractor(ABC):
    """
    Contract for all feature extractors.

    Subclasses implement :py:meth:`extract` for a single file.
    :py:meth:`extract_all` is provided as a convenience wrapper.
    """

    @abstractmethod
    def extract(self, filepath: str) -> DataPoint:
        """
        Extract features from *filepath* and return a populated
        :class:`~models.data_point.DataPoint`.
        """

    def extract_all(self, filepaths: List[str]) -> List[DataPoint]:
        """Run :py:meth:`extract` on every path in *filepaths*."""
        return [self.extract(fp) for fp in filepaths]


# ---------------------------------------------------------------------------
# Dummy implementation
# ---------------------------------------------------------------------------

class DummyFeatureExtractor(FeatureExtractor):
    """
    Assigns synthetic feature values without reading file contents.

    **Normal files** — placed deterministically around one of three latent
    cluster centres (seed from filename hash), with added Gaussian noise.
    The same filename always yields the same feature values.

    **Outlier files** — filenames that begin with ``"outlier_"`` are placed
    near a random extreme corner of the ``[0, 1]^10`` hypercube.  Because
    the cluster centres are constrained to the middle of the feature space,
    every outlier corner is clearly separated from every cluster in any
    possible 3-feature projection.

    Parameters
    ----------
    noise_std : float
        Standard deviation of the Gaussian noise added to normal points
        (default 0.06).
    """

    def __init__(self, noise_std: float = 0.06) -> None:
        self.noise_std = noise_std

    def extract(self, filepath: str) -> DataPoint:
        filename = os.path.basename(filepath)

        # Deterministic seed so the same filename → same features
        seed = abs(hash(filename)) % (2 ** 32)
        rng = np.random.default_rng(seed)

        if filename.startswith(OUTLIER_FILENAME_PREFIX):
            values = self._outlier_values(rng)
        else:
            values = self._cluster_values(rng)

        # Simulate a real, slow feature-extraction workload
        time.sleep(0.1)

        features = {name: float(v) for name, v in zip(FEATURE_NAMES, values)}
        return DataPoint(filename=filename, features=features)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _cluster_values(self, rng: np.random.Generator) -> np.ndarray:
        """Generate a point near a randomly chosen cluster centre."""
        centre = _CLUSTER_CENTRES[rng.integers(0, len(_CLUSTER_CENTRES))]
        return np.clip(
            centre + rng.normal(0.0, self.noise_std, len(FEATURE_NAMES)),
            0.0, 1.0,
        )

    def _outlier_values(self, rng: np.random.Generator) -> np.ndarray:
        """Generate a point near a randomly chosen extreme corner."""
        corner = _OUTLIER_CORNERS[rng.integers(0, len(_OUTLIER_CORNERS))]
        return np.clip(
            corner + rng.normal(0.0, 0.015, len(FEATURE_NAMES)),
            0.0, 1.0,
        )


# ---------------------------------------------------------------------------
# CSV loader
# ---------------------------------------------------------------------------

class CSVLoader:
    """
    Load data points from a user-supplied CSV file.

    Expected format
    ---------------
    - **First row**: column headers (required).
    - **``filename`` column**: identifier for each sample (string, required).
      This becomes :attr:`~models.data_point.DataPoint.filename`.
    - **All other columns**: treated as numeric features.  Column names become
      feature names; any number of feature columns ≥ 1 is accepted.
    - Rows where any feature value is missing or non-numeric are skipped
      silently (a count is available via :attr:`skipped_rows`).

    Example CSV::

        filename,aspect_ratio,brightness,contrast
        img_001.png,0.85,0.71,0.44
        img_002.png,0.62,0.55,0.38

    Parameters
    ----------
    filename_col : str
        Name of the column that holds the sample identifier (default
        ``"filename"``).  Matching is case-insensitive.
    """

    def __init__(self, filename_col: str = "filename") -> None:
        self._filename_col = filename_col.lower()
        self.skipped_rows: int = 0

    def load(self, path: str) -> List[DataPoint]:
        """
        Parse *path* and return a list of :class:`~models.data_point.DataPoint`.

        Raises
        ------
        ValueError
            If the file has no header row, no feature columns, or yields
            zero valid data rows.
        """
        self.skipped_rows = 0

        with open(path, newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)

            if not reader.fieldnames:
                raise ValueError("CSV file is empty or has no header row.")

            # Identify the filename column (case-insensitive match)
            fname_col = next(
                (c for c in reader.fieldnames if c.lower() == self._filename_col),
                None,
            )
            feature_cols = [
                c for c in reader.fieldnames
                if c.lower() != self._filename_col
            ]

            if not feature_cols:
                raise ValueError(
                    f"No feature columns found.  Every column except "
                    f"'{self._filename_col}' is treated as a feature."
                )

            data_points: List[DataPoint] = []
            for row_num, row in enumerate(reader, start=2):
                # Use the filename column if present, otherwise fall back to
                # the row number so every DataPoint still has an identifier.
                identifier = (
                    row[fname_col].strip() if fname_col and row.get(fname_col)
                    else f"row_{row_num}"
                )

                features: dict = {}
                bad = False
                for col in feature_cols:
                    raw = row.get(col, "").strip()
                    try:
                        features[col] = float(raw)
                    except ValueError:
                        bad = True
                        break

                if bad:
                    self.skipped_rows += 1
                    continue

                data_points.append(
                    DataPoint(filename=identifier, features=features)
                )

        if not data_points:
            raise ValueError(
                "No valid data rows found in the CSV file.  "
                "Check that all feature columns contain numeric values."
            )

        return data_points
