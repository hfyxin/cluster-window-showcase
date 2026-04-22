"""Dialog for configuring a clustering run."""
from typing import List, Optional, Tuple

from PyQt6.QtWidgets import (
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QComboBox,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.clusterer import Clusterer, HDBSCANClusterer, KMeansClusterer
from models.data_point import FEATURE_NAMES as _DEFAULT_FEATURE_NAMES


# ---------------------------------------------------------------------------
# Per-method descriptions shown beneath the algorithm selector
# ---------------------------------------------------------------------------

_METHOD_DESCRIPTIONS = [
    # K-Means
    (
        "<b>K-Means</b> — partition into a fixed number of clusters.<br>"
        "<small>Uses IsolationForest to pre-detect and exclude outliers "
        "before fitting, so tight outlier groups do not hijack a centroid."
        "</small>"
    ),
    # HDBSCAN
    (
        "<b>HDBSCAN</b> — hierarchical density-based, no cluster count needed.<br>"
        "<small>Builds a cluster hierarchy and extracts the most stable clusters. "
        "More robust to varying densities than DBSCAN — only "
        "<i>min_cluster_size</i> needs tuning. Sparse points are labelled "
        "as outliers automatically.</small>"
    ),
]


class FeatureSelectDialog(QDialog):
    """
    Lets the user pick an algorithm, three distinct features, and the
    algorithm-specific parameters before a clustering run is launched.

    The last three features chosen are remembered across dialog instances
    (class-level state) so repeated experiments require minimal re-clicking.

    Usage::

        dialog = FeatureSelectDialog(parent=self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            features, clusterer = dialog.get_selection()
    """

    # All class-level state below persists across dialog instances (for the
    # lifetime of the application process) so repeated experiments require
    # minimal re-clicking.

    # Last three feature names chosen; None until first acceptance.
    _last_features: Optional[List[str]] = None

    # Last algorithm index (0 = K-Means, 1 = HDBSCAN); None until first acceptance.
    _last_method_idx: Optional[int] = None

    # Last K-Means parameter; None until first acceptance.
    _last_n_clusters: Optional[int] = None

    # Last HDBSCAN parameters; None until first acceptance.
    _last_min_cluster_size: Optional[int] = None
    _last_min_samples: Optional[int] = None

    def __init__(
        self,
        parent=None,
        feature_names: List[str] = _DEFAULT_FEATURE_NAMES,
    ) -> None:
        super().__init__(parent)
        self._feature_names = feature_names
        self.setWindowTitle("Configure Clustering")
        self.setMinimumWidth(400)
        self._build_ui()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(12)

        # ---- Algorithm selector ----
        algo_row = QHBoxLayout()
        algo_row.addWidget(QLabel("Algorithm:"))
        self._method_combo = QComboBox()
        self._method_combo.addItems(["K-Means", "HDBSCAN"])
        self._method_combo.setMinimumWidth(120)
        algo_row.addWidget(self._method_combo)
        algo_row.addStretch()
        root.addLayout(algo_row)

        # Description label — updates when the algorithm changes
        self._desc_label = QLabel()
        self._desc_label.setWordWrap(True)
        self._desc_label.setStyleSheet("color: #555; padding: 2px 0;")
        root.addWidget(self._desc_label)

        self._method_combo.currentIndexChanged.connect(self._on_method_changed)

        # ---- Feature selectors (shared by all methods) ----
        feat_box = QWidget()
        feat_form = QFormLayout(feat_box)
        feat_form.setContentsMargins(0, 4, 0, 4)
        feat_form.setSpacing(8)

        self._feature_combos: List[QComboBox] = []
        for idx in range(3):
            combo = QComboBox()
            combo.addItems(self._feature_names)
            combo.setCurrentIndex(min(idx, len(self._feature_names) - 1))
            self._feature_combos.append(combo)
            feat_form.addRow(f"Feature {idx + 1}:", combo)

        # Restore the last-used feature selections if available and valid
        # for the current feature set.
        if FeatureSelectDialog._last_features is not None:
            for combo, name in zip(self._feature_combos, FeatureSelectDialog._last_features):
                idx = combo.findText(name)
                if idx >= 0:
                    combo.setCurrentIndex(idx)

        root.addWidget(feat_box)

        # ---- Method-specific parameters (stacked) ----
        self._params_stack = QStackedWidget()

        # -- Page 0: K-Means --
        kmeans_page = QWidget()
        kmeans_form = QFormLayout(kmeans_page)
        kmeans_form.setContentsMargins(0, 0, 0, 0)
        kmeans_form.setSpacing(8)

        self._n_clusters_spin = QSpinBox()
        self._n_clusters_spin.setRange(1, 20)
        self._n_clusters_spin.setValue(3)
        self._n_clusters_spin.setToolTip("k = 1 groups all inliers into a single cluster.")
        kmeans_form.addRow("Number of clusters (k):", self._n_clusters_spin)

        self._params_stack.addWidget(kmeans_page)

        # -- Page 1: HDBSCAN --
        hdbscan_page = QWidget()
        hdbscan_form = QFormLayout(hdbscan_page)
        hdbscan_form.setContentsMargins(0, 0, 0, 0)
        hdbscan_form.setSpacing(8)

        self._min_cluster_size_spin = QSpinBox()
        self._min_cluster_size_spin.setRange(2, 200)
        self._min_cluster_size_spin.setValue(5)
        self._min_cluster_size_spin.setToolTip(
            "Minimum number of points to form a cluster.\n"
            "Larger values → fewer, coarser clusters.\n"
            "Start around 5 and adjust based on dataset size."
        )
        hdbscan_form.addRow("Min. cluster size:", self._min_cluster_size_spin)

        self._hdbscan_min_samples_spin = QSpinBox()
        self._hdbscan_min_samples_spin.setRange(1, 200)
        self._hdbscan_min_samples_spin.setValue(3)
        self._hdbscan_min_samples_spin.setToolTip(
            "Controls how conservative outlier labelling is.\n"
            "Smaller values → fewer points marked as outliers.\n"
            "Typically set to a value ≤ min_cluster_size."
        )
        hdbscan_form.addRow("Min. samples:", self._hdbscan_min_samples_spin)

        self._params_stack.addWidget(hdbscan_page)

        root.addWidget(self._params_stack)

        # Connect method combo → switch parameter page
        self._method_combo.currentIndexChanged.connect(
            self._params_stack.setCurrentIndex
        )

        # ---- OK / Cancel buttons ----
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        run_btn = QPushButton("Run Clustering")
        run_btn.setDefault(True)
        cancel_btn = QPushButton("Cancel")
        run_btn.clicked.connect(self._on_accept)
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(run_btn)
        btn_row.addWidget(cancel_btn)
        root.addLayout(btn_row)

        # ---- Restore last-used settings (if any) ----
        # Algorithm + parameter page first so the stacked widget shows the
        # right page before the description label is refreshed.
        if FeatureSelectDialog._last_method_idx is not None:
            self._method_combo.setCurrentIndex(FeatureSelectDialog._last_method_idx)

        if FeatureSelectDialog._last_n_clusters is not None:
            self._n_clusters_spin.setValue(FeatureSelectDialog._last_n_clusters)

        if FeatureSelectDialog._last_min_cluster_size is not None:
            self._min_cluster_size_spin.setValue(FeatureSelectDialog._last_min_cluster_size)

        if FeatureSelectDialog._last_min_samples is not None:
            self._hdbscan_min_samples_spin.setValue(FeatureSelectDialog._last_min_samples)

        # Populate description for the current (possibly restored) algorithm
        self._on_method_changed(self._method_combo.currentIndex())

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_selection(self) -> Optional[Tuple[List[str], Clusterer]]:
        """
        Return ``(feature_names, clusterer)`` after acceptance,
        or ``None`` if the dialog was rejected.

        The returned *clusterer* is already constructed with the chosen
        parameters — just call ``clusterer.fit(data_points, feature_names)``.
        """
        if self.result() != QDialog.DialogCode.Accepted:
            return None

        features = [c.currentText() for c in self._feature_combos]
        method_idx = self._method_combo.currentIndex()

        if method_idx == 0:
            clusterer: Clusterer = KMeansClusterer(
                n_clusters=self._n_clusters_spin.value()
            )
        else:
            clusterer = HDBSCANClusterer(
                min_cluster_size=self._min_cluster_size_spin.value(),
                min_samples=self._hdbscan_min_samples_spin.value(),
            )

        return features, clusterer

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_method_changed(self, index: int) -> None:
        self._desc_label.setText(_METHOD_DESCRIPTIONS[index])

    def _on_accept(self) -> None:
        features = [c.currentText() for c in self._feature_combos]
        if len(set(features)) < 3:
            QMessageBox.warning(
                self,
                "Duplicate Features",
                "All three feature selections must be <b>different</b>. "
                "Please adjust your choices.",
            )
            return

        # Persist all settings so the next dialog opens fully pre-filled.
        FeatureSelectDialog._last_features = features
        FeatureSelectDialog._last_method_idx = self._method_combo.currentIndex()
        FeatureSelectDialog._last_n_clusters = self._n_clusters_spin.value()
        FeatureSelectDialog._last_min_cluster_size = self._min_cluster_size_spin.value()
        FeatureSelectDialog._last_min_samples = self._hdbscan_min_samples_spin.value()

        self.accept()
