"""Main application window."""
import os
import sys
import tempfile
from datetime import datetime
from typing import Dict, List, Optional

import joblib
import numpy
import sklearn

from PyQt6.QtCore import QThread, Qt, pyqtSignal
from PyQt6.QtGui import QFont, QIcon, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStatusBar,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)

from core.clusterer import Clusterer
from core.feature_extractor import CSVLoader, DummyFeatureExtractor, FeatureExtractor, OUTLIER_FILENAME_PREFIX
from models.cluster_result import ClusterResult
from models.data_point import DataPoint, FEATURE_NAMES
from ui.dialogs.feature_select_dialog import FeatureSelectDialog
from ui.widgets.plot_widget import PlotWidget, cluster_palette


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _make_color_swatch(r: float, g: float, b: float, size: int = 14) -> QIcon:
    """Return a solid-colour square ``QIcon`` for use next to a checkbox."""
    px = QPixmap(size, size)
    px.fill(Qt.GlobalColor.transparent)
    from PyQt6.QtGui import QPainter, QColor, QPen
    painter = QPainter(px)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    color = QColor(int(r * 255), int(g * 255), int(b * 255))
    painter.setBrush(color)
    painter.setPen(QPen(color.darker(140), 1))
    painter.drawRoundedRect(1, 1, size - 2, size - 2, 3, 3)
    painter.end()
    return QIcon(px)


# ---------------------------------------------------------------------------
# Demo-data configuration
# ---------------------------------------------------------------------------

_DEMO_NORMAL_COUNT = 90
_DEMO_OUTLIER_COUNT = 10


# ---------------------------------------------------------------------------
# Background worker
# ---------------------------------------------------------------------------

class _LoadWorker(QThread):
    """
    Extracts features one file at a time on a background thread.

    Signals
    -------
    progress(DataPoint, int, int)
        Emitted after each file: the loaded point, 1-based index, total count.
    finished()
        Emitted once all files have been processed successfully.
    error(str)
        Emitted with an error message string on failure.
    """

    progress: pyqtSignal = pyqtSignal(object, int, int)   # dp, current, total
    finished: pyqtSignal = pyqtSignal()
    error: pyqtSignal = pyqtSignal(str)

    def __init__(self, filepaths: List[str], extractor: FeatureExtractor) -> None:
        super().__init__()
        self._filepaths = filepaths
        self._extractor = extractor

    def run(self) -> None:
        total = len(self._filepaths)
        try:
            for i, fp in enumerate(self._filepaths):
                dp = self._extractor.extract(fp)
                self.progress.emit(dp, i + 1, total)
            self.finished.emit()
        except Exception as exc:
            self.error.emit(str(exc))


# ---------------------------------------------------------------------------
# Cluster worker thread
# ---------------------------------------------------------------------------

class _ClusterWorker(QThread):
    """
    Runs ``clusterer.fit()`` on a background thread so the UI stays responsive.

    Signals
    -------
    finished(ClusterResult)
        Emitted with the completed result on success.
    error(str)
        Emitted with a human-readable message on failure.
    """

    finished: pyqtSignal = pyqtSignal(object)   # ClusterResult
    error: pyqtSignal = pyqtSignal(str)

    def __init__(
        self,
        clusterer: Clusterer,
        data_points: List[DataPoint],
        feature_names: List[str],
    ) -> None:
        super().__init__()
        self._clusterer = clusterer
        self.data_points = data_points              # read by MainWindow slots
        self.feature_names = feature_names          # read by MainWindow slots
        self.method_name = (                        # read by MainWindow slots
            type(clusterer).__name__.replace("Clusterer", "")
        )

    def run(self) -> None:
        try:
            result = self._clusterer.fit(self.data_points, self.feature_names)
            self.finished.emit(result)
        except Exception as exc:
            self.error.emit(str(exc))


# ---------------------------------------------------------------------------
# Clustering progress dialog
# ---------------------------------------------------------------------------

class _ClusteringDialog(QDialog):
    """
    Window-modal "please wait" dialog displayed while the cluster worker runs.

    The dialog cannot be closed by the user (no close button, Escape is
    suppressed); it is dismissed programmatically by calling ``accept()``
    once the worker emits its result.
    """

    def __init__(
        self,
        method_name: str,
        param_summary: str,
        feature_names: List[str],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Thinking…")
        self.setWindowModality(Qt.WindowModality.WindowModal)
        # Hide the close button — the dialog is dismissed by the worker signal
        self.setWindowFlags(
            self.windowFlags() & ~Qt.WindowType.WindowCloseButtonHint
        )
        self.setMinimumWidth(340)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)

        # Algorithm + parameters
        algo_lbl = QLabel(f"<b>{method_name}</b>  —  {param_summary}")
        algo_lbl.setWordWrap(True)
        layout.addWidget(algo_lbl)

        # Feature list
        feat_lbl = QLabel(
            "<small>Features: " + ",  ".join(feature_names) + "</small>"
        )
        feat_lbl.setWordWrap(True)
        feat_lbl.setStyleSheet("color: #555;")
        layout.addWidget(feat_lbl)

        # Indeterminate progress bar (animated marquee)
        bar = QProgressBar()
        bar.setRange(0, 0)          # range(0,0) → indeterminate animation
        bar.setTextVisible(False)
        bar.setFixedHeight(14)
        layout.addWidget(bar)

    def reject(self) -> None:
        """Block Escape key and system-close so only accept() dismisses the dialog."""
        pass  # intentionally swallow close attempts from the user


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    """
    Top-level application window.

    Layout
    ------
    ┌────────────────┬──────────────────────────────────┐
    │  Sidebar       │  3-D scatter-plot (PlotWidget)   │
    │  · Actions     │                                  │
    │  · Summary     │  axis selectors + toolbar        │
    │  · File list   │                                  │
    └────────────────┴──────────────────────────────────┘
    """

    def __init__(self) -> None:
        super().__init__()
        self._data_points: List[DataPoint] = []
        self._cluster_result: Optional[ClusterResult] = None
        self._feature_names: List[str] = list(FEATURE_NAMES)  # updated on every load
        self._extractor: FeatureExtractor = DummyFeatureExtractor()
        self._load_worker: Optional[_LoadWorker] = None
        self._cluster_worker: Optional[_ClusterWorker] = None
        self._demo_folder: Optional[str] = None  # cleaned up on next demo load
        self._cluster_checkboxes: List[QCheckBox] = []

        # Parallel to _data_points: True = shown/active, False = hidden/excluded.
        # Updated whenever a file-list checkbox is toggled.
        self._active_mask: List[bool] = []

        # Maps filename → cluster label (−1 = outlier, 0+ = cluster index).
        # Built once per clustering run and never mutated afterwards; acts as
        # the stable source of truth when the active set changes post-clustering.
        self._cluster_label_map: Dict[str, int] = {}

        self.setWindowTitle("Clustering Showcase")
        self.setMinimumSize(1150, 860)

        self._build_ui()
        self._refresh_button_states()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)

        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)
        root.addWidget(self._build_sidebar(), stretch=0)
        root.addWidget(self._build_plot_panel(), stretch=1)

        status_bar = QStatusBar()
        self.setStatusBar(status_bar)
        self._status_label = QLabel("Ready.")
        status_bar.addWidget(self._status_label, stretch=1)

        self._progress_bar = QProgressBar()
        self._progress_bar.setFixedWidth(220)
        self._progress_bar.setFixedHeight(16)
        self._progress_bar.setTextVisible(True)
        self._progress_bar.setFormat("%v / %m files")
        self._progress_bar.setVisible(False)
        status_bar.addPermanentWidget(self._progress_bar)

    def _build_sidebar(self) -> QWidget:
        sidebar = QWidget()
        # Fixed width wide enough to show checkboxes + reasonably-long names.
        # A horizontal scroll bar on the file list handles anything longer.
        sidebar.setFixedWidth(260)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        # ---- Action buttons ----
        actions_box = QGroupBox("Actions")
        actions_layout = QVBoxLayout(actions_box)
        actions_layout.setSpacing(6)

        self._demo_btn = QPushButton("🎲  Load Demo Data")
        self._demo_btn.setToolTip(
            f"Auto-generate {_DEMO_NORMAL_COUNT} normal files + "
            f"{_DEMO_OUTLIER_COUNT} outliers and load them instantly."
        )
        self._demo_btn.setMinimumHeight(34)
        self._demo_btn.clicked.connect(self._on_load_demo)

        self._load_btn = QPushButton("📂  Load CSV…")
        self._load_btn.setToolTip(
            "Load a CSV file where each row is one data sample.\n"
            "Required column: 'filename'  (sample identifier).\n"
            "All other columns are treated as numeric features.\n"
            "Any number of features ≥ 1 is accepted."
        )
        self._load_btn.setMinimumHeight(34)
        self._load_btn.clicked.connect(self._on_load)

        self._cluster_btn = QPushButton("⚙  Generate Cluster")
        self._cluster_btn.setToolTip(
            "Choose three features and a cluster count, then run clustering.\n"
            "Only ticked (active) files are used."
        )
        self._cluster_btn.setMinimumHeight(34)
        self._cluster_btn.clicked.connect(self._on_generate_cluster)

        self._export_btn = QPushButton("💾  Export as Pickle…")
        self._export_btn.setToolTip(
            "Save the cluster model and all data to a .pkl file."
        )
        self._export_btn.setMinimumHeight(34)
        self._export_btn.clicked.connect(self._on_export)

        for btn in (self._demo_btn, self._load_btn,
                    self._cluster_btn, self._export_btn):
            actions_layout.addWidget(btn)

        layout.addWidget(actions_box)

        # ---- Summary panel ----
        summary_box = QGroupBox("Summary")
        summary_layout = QVBoxLayout(summary_box)
        summary_layout.setSpacing(4)

        self._lbl_files    = QLabel("Files loaded:  —")
        self._lbl_clusters = QLabel("Clusters:  —")
        self._lbl_outliers = QLabel("Outliers:  —")
        self._lbl_features = QLabel("Features used:  —")

        for lbl in (self._lbl_files, self._lbl_clusters,
                    self._lbl_outliers, self._lbl_features):
            lbl.setWordWrap(True)
            summary_layout.addWidget(lbl)

        layout.addWidget(summary_box)

        # ---- Cluster visibility panel ----
        self._cluster_vis_box = QGroupBox("Cluster Visibility")
        cluster_vis_outer = QVBoxLayout(self._cluster_vis_box)
        cluster_vis_outer.setContentsMargins(4, 4, 4, 4)
        cluster_vis_outer.setSpacing(0)

        # Scrollable area so a large k doesn't overflow the sidebar
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._cluster_vis_inner = QWidget()
        self._cluster_vis_layout = QVBoxLayout(self._cluster_vis_inner)
        self._cluster_vis_layout.setContentsMargins(2, 2, 2, 2)
        self._cluster_vis_layout.setSpacing(4)
        self._cluster_vis_layout.addStretch()

        scroll.setWidget(self._cluster_vis_inner)
        cluster_vis_outer.addWidget(scroll)

        self._cluster_vis_box.setVisible(False)
        layout.addWidget(self._cluster_vis_box)

        # ---- Loaded file list ----
        files_box = QGroupBox("Loaded Files")
        files_layout = QVBoxLayout(files_box)
        self._file_list = QListWidget()
        self._file_list.setSelectionMode(
            QListWidget.SelectionMode.SingleSelection
        )
        small_font = QFont()
        small_font.setPointSize(8)
        self._file_list.setFont(small_font)
        self._file_list.setToolTip(
            "Tick/untick to include or exclude a file from the plot and clustering.\n"
            "Click a filename to highlight it on the plot."
        )
        # Horizontal scroll bar so long filenames are fully readable
        self._file_list.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        # Click on text/label → highlight on plot
        self._file_list.itemClicked.connect(self._on_file_selected)
        # Checkbox toggle → update active mask + refresh plot
        self._file_list.itemChanged.connect(self._on_file_item_changed)
        files_layout.addWidget(self._file_list)

        layout.addWidget(files_box, stretch=1)

        return sidebar

    def _build_plot_panel(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)

        self._plot_widget = PlotWidget()
        self._plot_widget.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        layout.addWidget(self._plot_widget)

        return container

    # ------------------------------------------------------------------
    # Button slots
    # ------------------------------------------------------------------

    def _on_load_demo(self) -> None:
        """
        Create a temporary folder with synthetic normal + outlier files and
        load them, so the application can be demonstrated without any real data.
        """
        # Clean up previous demo folder (best-effort)
        if self._demo_folder and os.path.isdir(self._demo_folder):
            try:
                for name in os.listdir(self._demo_folder):
                    os.remove(os.path.join(self._demo_folder, name))
                os.rmdir(self._demo_folder)
            except OSError:
                pass

        self._demo_folder = tempfile.mkdtemp(prefix="cluster_demo_")

        # Normal data files
        for i in range(_DEMO_NORMAL_COUNT):
            path = os.path.join(self._demo_folder, f"data_{i + 1:03d}.bin")
            with open(path, "wb") as fh:
                fh.write(b"\x00")   # content unused by DummyFeatureExtractor

        # Deliberate outlier files (named with the special prefix)
        for i in range(_DEMO_OUTLIER_COUNT):
            path = os.path.join(
                self._demo_folder, f"{OUTLIER_FILENAME_PREFIX}{i + 1:02d}.bin"
            )
            with open(path, "wb") as fh:
                fh.write(b"\x00")

        filepaths = sorted([
            os.path.join(self._demo_folder, name)
            for name in os.listdir(self._demo_folder)
        ])

        self._set_status(
            f"Demo: loading {_DEMO_NORMAL_COUNT} normal + "
            f"{_DEMO_OUTLIER_COUNT} outlier files…"
        )
        self._start_loading(filepaths)

    def _on_load(self) -> None:
        """Open a CSV file and load all data points from it."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load CSV Data",
            "",
            "CSV files (*.csv);;All files (*)",
        )
        if not path:
            return

        self._set_status(f"Loading {os.path.basename(path)}…")
        self._load_btn.setEnabled(False)
        self._demo_btn.setEnabled(False)
        self._cluster_btn.setEnabled(False)

        try:
            loader = CSVLoader()
            data_points = loader.load(path)
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", str(exc))
            self._set_status("Load failed.")
            self._load_btn.setEnabled(True)
            self._demo_btn.setEnabled(True)
            self._refresh_button_states()
            return

        # Derive feature names from the first data point (all rows share the
        # same columns since CSVLoader validates this implicitly).
        feature_names = list(data_points[0].features.keys())

        # Reset all state
        self._data_points = data_points
        self._active_mask = [True] * len(data_points)
        self._cluster_result = None
        self._cluster_label_map = {}
        self._feature_names = feature_names

        # Rebuild the file list with checkboxes; block itemChanged during bulk add
        self._file_list.blockSignals(True)
        self._file_list.clearSelection()
        self._file_list.clear()
        for dp in data_points:
            item = QListWidgetItem(dp.filename)
            item.setCheckState(Qt.CheckState.Checked)
            item.setToolTip(dp.filename)   # full name on hover for long filenames
            self._file_list.addItem(item)
        self._file_list.blockSignals(False)

        self._plot_widget.update_feature_names(feature_names)
        self._plot_widget.set_data(data_points)
        self._update_cluster_panel()
        self._refresh_summary_labels()
        self._refresh_button_states()

        skipped = loader.skipped_rows
        skip_note = f"  ({skipped} row(s) skipped)" if skipped else ""
        self._set_status(
            f"Loaded {len(data_points)} sample(s) from "
            f"{os.path.basename(path)}{skip_note}"
        )
        self._load_btn.setEnabled(True)
        self._demo_btn.setEnabled(True)

    def _on_generate_cluster(self) -> None:
        """
        Show the configure-clustering dialog, then run the chosen algorithm on
        a background thread so the UI stays responsive during fitting.
        """
        if not self._data_points:
            return

        dialog = FeatureSelectDialog(self, feature_names=self._feature_names)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        selection = dialog.get_selection()
        if selection is None:
            return

        feature_names, clusterer = selection

        # Only cluster the ticked (active) files
        active_points = self._get_active_points()
        if not active_points:
            QMessageBox.warning(
                self, "No Active Files",
                "All files are unticked.\n"
                "Please tick at least some files before clustering.",
            )
            return

        method_name = type(clusterer).__name__.replace("Clusterer", "")
        self._set_status(
            f"Running {method_name}  ({clusterer.param_summary})  |  "
            f"features: {', '.join(feature_names)}…"
        )

        # Sync the plot to exactly the active set before the result arrives
        self._plot_widget.set_data(active_points)

        # Disable action buttons for the duration of the run
        self._cluster_btn.setEnabled(False)
        self._demo_btn.setEnabled(False)
        self._load_btn.setEnabled(False)
        self._export_btn.setEnabled(False)

        # Show the "please wait" dialog (non-blocking — show(), not exec())
        self._cluster_busy_dlg = _ClusteringDialog(
            method_name=method_name,
            param_summary=clusterer.param_summary,
            feature_names=feature_names,
            parent=self,
        )

        # Start the worker thread and wire its signals
        self._cluster_worker = _ClusterWorker(clusterer, active_points, feature_names)
        self._cluster_worker.finished.connect(self._on_cluster_finished)
        self._cluster_worker.error.connect(self._on_cluster_error)
        self._cluster_worker.start()

        # Show after start() so the dialog appears right as work begins
        self._cluster_busy_dlg.show()

    def _on_cluster_finished(self, result: ClusterResult) -> None:
        """Called on the main thread when the cluster worker completes successfully."""
        self._cluster_busy_dlg.accept()

        # Build the filename → label map from the points the worker operated on.
        # This is the permanent record of each point's cluster membership and is
        # used by _build_adjusted_cluster_result whenever the active set changes.
        self._cluster_label_map = {
            dp.filename: int(lbl)
            for dp, lbl in zip(self._cluster_worker.data_points, result.labels)
        }

        self._cluster_result = result
        method_name = self._cluster_worker.method_name
        feature_names = self._cluster_worker.feature_names
        n_outliers = int((result.labels == -1).sum())

        self._plot_widget.set_cluster_result(result)
        self._update_cluster_panel()
        self._refresh_summary_labels()
        self._refresh_button_states()

        self._demo_btn.setEnabled(True)
        self._load_btn.setEnabled(True)

        self._set_status(
            f"{method_name} complete — {result.n_clusters} cluster(s), "
            f"{n_outliers} outlier(s)  |  "
            f"features: {', '.join(feature_names)}"
        )

    def _on_cluster_error(self, message: str) -> None:
        """Called on the main thread when the cluster worker raises an exception."""
        self._cluster_busy_dlg.accept()

        QMessageBox.critical(self, "Clustering Error", message)
        self._set_status("Clustering failed.")

        self._demo_btn.setEnabled(True)
        self._load_btn.setEnabled(True)
        self._refresh_button_states()

    def _on_export(self) -> None:
        """Pickle the cluster result and all data to a user-chosen .pkl file."""
        if self._cluster_result is None:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = f"cluster_result_{timestamp}.pkl"

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Pickle File",
            default_name,
            "Pickle files (*.pkl);;All files (*)",
        )
        if not path:
            return

        # ---------------------------------------------------------------------------
        # Serialisation choice: joblib into a single .pkl file
        #
        # Requirements that shaped this decision:
        #   • Everything (fitted model + data + metadata) must live in one file.
        #   • The fitted sklearn model must be re-usable later (.predict on new
        #     data), so it cannot be reduced to plain numbers.
        #
        # Why joblib instead of raw pickle:
        #   • joblib is sklearn's own recommended serialiser.  It uses a more
        #     stable internal format and handles large numpy arrays more
        #     efficiently (memory-mapped on load, compressed storage).
        #   • Raw pickle is still under the hood, but joblib adds framing that
        #     makes it easier to detect and recover from partial writes.
        #
        # Version fragility mitigation:
        #   • sklearn model objects are tightly coupled to the sklearn version
        #     that created them.  Unpickling with a different version can silently
        #     produce wrong results or raise an error.
        #   • We embed the exact Python, numpy, and sklearn versions at export
        #     time.  On load, callers should compare these against the current
        #     environment and warn before using the model if they differ.
        # ---------------------------------------------------------------------------
        payload = {
            "model":               self._cluster_result.model,
            "labels":              self._cluster_result.labels,
            "feature_names_used":  self._cluster_result.feature_names,
            "n_clusters":          self._cluster_result.n_clusters,
            "data_points":         self._get_active_points(),
            "export_timestamp":    datetime.now().isoformat(),
            # Version stamps — compare these on load to detect environment drift
            "_versions": {
                "python":  sys.version,
                "numpy":   numpy.__version__,
                "sklearn": sklearn.__version__,
            },
        }

        try:
            joblib.dump(payload, path)
        except OSError as exc:
            QMessageBox.critical(self, "Export Error", str(exc))
            self._set_status("Export failed.")
            return

        self._set_status(f"Exported → {path}")
        QMessageBox.information(
            self,
            "Export Successful",
            f"Cluster data saved to:\n{path}",
        )

    # ------------------------------------------------------------------
    # Worker helpers
    # ------------------------------------------------------------------

    def _start_loading(self, filepaths: List[str]) -> None:
        """Kick off the background load worker for the given file list."""
        self._load_btn.setEnabled(False)
        self._demo_btn.setEnabled(False)
        self._cluster_btn.setEnabled(False)

        # Reset all data state immediately so the UI reflects a fresh load
        self._data_points = []
        self._active_mask = []
        self._cluster_result = None
        self._cluster_label_map = {}
        self._feature_names = list(FEATURE_NAMES)  # demo always uses feat1–feat10

        self._file_list.blockSignals(True)
        self._file_list.clearSelection()
        self._file_list.clear()
        self._file_list.blockSignals(False)

        self._plot_widget.update_feature_names(self._feature_names)
        self._plot_widget.clear()
        self._update_cluster_panel()
        self._refresh_summary_labels()

        # Show and initialise the progress bar
        self._progress_bar.setMaximum(len(filepaths))
        self._progress_bar.setValue(0)
        self._progress_bar.setVisible(True)

        self._load_worker = _LoadWorker(filepaths, self._extractor)
        self._load_worker.progress.connect(self._on_load_progress)
        self._load_worker.finished.connect(self._on_load_finished)
        self._load_worker.error.connect(self._on_load_error)
        self._load_worker.start()

    def _on_load_progress(self, dp: DataPoint, current: int, total: int) -> None:
        """
        Called from the main thread (via queued signal) after each file loads.

        Appends the new point, updates the file list, refreshes the plot
        incrementally, and advances the progress bar.
        """
        self._data_points.append(dp)
        self._active_mask.append(True)

        # Add filename to the list widget (block itemChanged during programmatic add)
        item = QListWidgetItem(dp.filename)
        item.setCheckState(Qt.CheckState.Checked)
        item.setToolTip(dp.filename)   # full name on hover for long filenames
        self._file_list.blockSignals(True)
        self._file_list.addItem(item)
        self._file_list.blockSignals(False)
        # Auto-scroll so the newest entry is always visible
        self._file_list.scrollToBottom()

        # Incremental plot refresh (view state preserved across calls)
        self._plot_widget.set_data(self._data_points)

        # Progress bar + status line
        self._progress_bar.setValue(current)
        self._set_status(
            f"Loading…  {current} / {total} file(s)"
            + (f"  —  {total - current} remaining" if current < total else "")
        )

    def _on_load_finished(self) -> None:
        """Called once the worker has processed every file."""
        self._progress_bar.setVisible(False)
        self._progress_bar.setValue(0)

        self._refresh_summary_labels()
        self._refresh_button_states()
        self._set_status(f"Loaded {len(self._data_points)} file(s) successfully.")
        self._load_btn.setEnabled(True)
        self._demo_btn.setEnabled(True)

    def _on_load_error(self, message: str) -> None:
        self._progress_bar.setVisible(False)
        self._progress_bar.setValue(0)
        QMessageBox.critical(
            self, "Load Error",
            f"Feature extraction failed:\n{message}",
        )
        self._set_status("Load failed.")
        self._load_btn.setEnabled(True)
        self._demo_btn.setEnabled(True)
        self._refresh_button_states()

    def _on_file_selected(self, item: QListWidgetItem) -> None:
        """
        Called when the user clicks a filename in the file list.

        Finds the corresponding active :class:`~models.data_point.DataPoint`
        (skipping any unchecked entries) and asks the plot widget to highlight
        it with a gold ring.
        """
        target = item.text()
        # Walk through data_points in order, counting only active ones, so
        # the resulting index aligns with what set_data passed to the plot.
        active_idx = 0
        for orig_idx, dp in enumerate(self._data_points):
            if not self._active_mask[orig_idx]:
                continue
            if dp.filename == target:
                self._plot_widget.select_point(active_idx)
                return
            active_idx += 1

    def _on_file_item_changed(self, item: QListWidgetItem) -> None:
        """
        Called when a file-list checkbox is toggled by the user.

        Updates :py:attr:`_active_mask` and redraws the plot with only the
        ticked files.  Any existing cluster result is *preserved*: cluster
        labels for the active subset are looked up from
        :py:attr:`_cluster_label_map` (the stable record built at clustering
        time) and re-applied so that boundaries remain intact.
        """
        row = self._file_list.row(item)
        if row < 0 or row >= len(self._active_mask):
            return

        checked = item.checkState() == Qt.CheckState.Checked
        if self._active_mask[row] == checked:
            return  # spurious signal — state unchanged

        self._active_mask[row] = checked
        active_points = self._get_active_points()

        # Refresh the scatter plot with the new active set.
        # set_data clears the plot's internal cluster state, so we immediately
        # re-apply an adjusted result built from the stable label map.
        self._plot_widget.set_data(active_points)

        adjusted = self._build_adjusted_cluster_result(active_points)
        if adjusted is not None:
            self._cluster_result = adjusted
            self._plot_widget.set_cluster_result(adjusted)
        else:
            self._cluster_result = None

        self._update_cluster_panel()
        self._refresh_summary_labels()
        self._refresh_button_states()

        n_active = sum(self._active_mask)
        n_total = len(self._active_mask)
        if n_active < n_total:
            self._set_status(f"{n_active} / {n_total} files active.")
        else:
            self._set_status(f"All {n_total} files active.")

    # ------------------------------------------------------------------
    # State synchronisation helpers
    # ------------------------------------------------------------------

    def _get_active_points(self) -> List[DataPoint]:
        """Return only the data points whose file-list checkbox is ticked."""
        return [
            dp for dp, active in zip(self._data_points, self._active_mask)
            if active
        ]

    def _build_adjusted_cluster_result(
        self, active_points: List[DataPoint]
    ) -> Optional[ClusterResult]:
        """
        Construct a :class:`ClusterResult` whose labels cover exactly
        *active_points*, using :py:attr:`_cluster_label_map` as the source.

        Points not present in the map (i.e. never clustered) receive label
        ``−1`` (treated as outliers).  Returns ``None`` when no cluster
        labels are available or no clusters survive the active filter.
        """
        if not self._cluster_label_map or self._cluster_result is None:
            return None

        import numpy as np
        labels = np.array(
            [self._cluster_label_map.get(dp.filename, -1) for dp in active_points],
            dtype=int,
        )
        n_clusters = int(len(set(labels.tolist()) - {-1}))
        if n_clusters == 0:
            return None

        return ClusterResult(
            model=self._cluster_result.model,
            labels=labels,
            feature_names=self._cluster_result.feature_names,
            n_clusters=n_clusters,
        )

    def _update_cluster_panel(self) -> None:
        """
        Rebuild the cluster-visibility checkbox list to match the current
        :py:attr:`_cluster_result`.  Hides the panel when there is no result.
        """
        # Remove old checkboxes
        for cb in self._cluster_checkboxes:
            self._cluster_vis_layout.removeWidget(cb)
            cb.deleteLater()
        self._cluster_checkboxes.clear()

        if self._cluster_result is None:
            self._cluster_vis_box.setVisible(False)
            return

        result = self._cluster_result
        palette = cluster_palette(result.n_clusters)

        for k in range(result.n_clusters):
            n_pts = int((result.labels == k).sum())
            r, g, b, _ = palette[k]
            icon = _make_color_swatch(r, g, b)

            cb = QCheckBox(f"  Cluster {k}   (n = {n_pts})")
            cb.setIcon(icon)
            cb.setChecked(True)
            # Use a default-arg capture to freeze `k` for each lambda
            cb.toggled.connect(
                lambda checked, cluster_k=k: self._on_cluster_visibility_changed(cluster_k, checked)
            )

            # Insert before the trailing stretch (last item)
            insert_pos = self._cluster_vis_layout.count() - 1
            self._cluster_vis_layout.insertWidget(insert_pos, cb)
            self._cluster_checkboxes.append(cb)

        self._cluster_vis_box.setVisible(True)

    def _on_cluster_visibility_changed(self, k: int, checked: bool) -> None:
        """Relay a checkbox toggle to the plot widget."""
        self._plot_widget.set_cluster_visibility(k, checked)

    def _refresh_button_states(self) -> None:
        has_data = bool(self._get_active_points())
        has_cluster = self._cluster_result is not None
        self._cluster_btn.setEnabled(has_data)
        self._export_btn.setEnabled(has_cluster)

    def _refresh_summary_labels(self) -> None:
        n_total = len(self._data_points)
        n_active = sum(self._active_mask) if self._active_mask else n_total

        if n_total == 0:
            self._lbl_files.setText("Files loaded:  —")
        elif n_active < n_total:
            self._lbl_files.setText(
                f"Files loaded:  {n_total}  ({n_active} active)"
            )
        else:
            self._lbl_files.setText(f"Files loaded:  {n_total}")

        if self._cluster_result is not None:
            n_outliers = int((self._cluster_result.labels == -1).sum())
            n_inliers  = n_active - n_outliers
            self._lbl_clusters.setText(
                f"Clusters:  {self._cluster_result.n_clusters}  "
                f"({n_inliers} pts)"
            )
            self._lbl_outliers.setText(f"Outliers:  {n_outliers}")
            self._lbl_features.setText(
                "Features used:\n  " +
                ",  ".join(self._cluster_result.feature_names)
            )
        else:
            self._lbl_clusters.setText("Clusters:  —")
            self._lbl_outliers.setText("Outliers:  —")
            self._lbl_features.setText("Features used:  —")

    def _set_status(self, message: str) -> None:
        self._status_label.setText(message)
