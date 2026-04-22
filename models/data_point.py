"""Data model for a single data record."""
from dataclasses import dataclass, field
from typing import Dict


# The canonical ordered list of feature names used across the whole application.
FEATURE_NAMES: list[str] = [f"feat{i}" for i in range(1, 11)]


@dataclass
class DataPoint:
    """
    Represents one data file after feature extraction.

    Attributes
    ----------
    filename : str
        Base name of the source file (no directory path).
    features : Dict[str, float]
        Mapping from feature name → numeric value.
    """

    filename: str
    features: Dict[str, float] = field(default_factory=dict)

    def feature_vector(self, names: list[str]) -> list[float]:
        """Return feature values in the order specified by *names*."""
        return [self.features[n] for n in names]
