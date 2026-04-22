"""
Interactive scatter-plot widget — supports both 3-D and 2-D modes.

Embeds a matplotlib Figure inside a QWidget and re-renders whenever:
  - new data points are supplied via :py:meth:`set_data`
  - a cluster result is supplied via :py:meth:`set_cluster_result`
  - the user changes any of the three axis-feature drop-downs
  - the user toggles the **Flat (2D)** checkbox

Interactive features:
  - **View persistence** — in 3-D mode the axes object is reused across
    redraws (``ax.cla()``), so azimuth, elevation and zoom set by the user
    are never reset by a data update or axis-combo change.
  - **Flat (2D) mode** — a checkbox disables the Z axis and switches the
    plot to a standard 2-D scatter plot with a 2-D convex hull.
  - **Hover tooltip** — moving the cursor near a point shows its filename
    and the displayed feature values.
  - **Selection highlight** — :py:meth:`select_point` draws a gold ring
    around a chosen point (driven by the file-list panel).
  - **Per-cluster visibility** — :py:meth:`set_cluster_visibility` hides
    a cluster's colour and hull, showing its points as neutral grey
    instead, without affecting any other visual state.
"""
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import matplotlib.cm as cm
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)
from matplotlib.patches import Ellipse as MplEllipse, Polygon as MplPolygon
from mpl_toolkits.mplot3d import Axes3D           # noqa: F401 – registers '3d'
from mpl_toolkits.mplot3d import proj3d as _proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull, QhullError

from PyQt6.QtCore import QPoint
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from models.data_point import DataPoint, FEATURE_NAMES
from models.cluster_result import ClusterResult


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def cluster_palette(n_clusters: int) -> np.ndarray:
    """
    Return an ``(n_clusters, 4)`` RGBA array for cluster colours.

    Uses matplotlib's ``tab10`` colourmap with evenly-spaced samples so
    that the same index always maps to the same colour.  Exported so that
    other widgets (e.g. the cluster-visibility panel) can match exactly.
    """
    return cm.tab10(np.linspace(0, 1, max(n_clusters, 1)))


# ---------------------------------------------------------------------------
# Appearance constants
# ---------------------------------------------------------------------------

_OUTLIER_COLOR: Tuple[float, ...] = (0.45, 0.45, 0.45, 0.85)

# Points belonging to a *hidden* cluster are drawn in this neutral colour
_HIDDEN_COLOR: Tuple[float, ...] = (0.78, 0.78, 0.78, 0.22)
_HIDDEN_SIZE = 18

_HULL_FACE_ALPHA = 0.10
_HULL_EDGE_ALPHA = 0.45

# 3-sigma covariance ellipse / ellipsoid
_ELLIPSOID_FACE_ALPHA = 0.08
_ELLIPSOID_EDGE_ALPHA = 0.55

# Cursor must be within this many screen pixels to trigger a tooltip
_HOVER_THRESHOLD_PX = 14

# Default 3-D view angles when axes are first created
_DEFAULT_ELEV = 30.0
_DEFAULT_AZIM = -60.0
_DEFAULT_DIST = 10.0


class PlotWidget(QWidget):
    """
    A self-contained scatter-plot panel (3-D or 2-D).

    Public interface
    ----------------
    set_data(data_points)              Replace loaded data; clear cluster state.
    set_cluster_result(result)         Overlay cluster labels and redraw.
    set_cluster_visibility(k, vis)     Show / hide cluster *k*.
    select_point(idx)                  Highlight a data point by index.
    deselect_point()                   Remove the highlight.
    clear()                            Reset everything to an empty state.
    refresh_plot()                     Force a full redraw (called automatically).
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        self._data_points: List[DataPoint] = []
        self._cluster_result: Optional[ClusterResult] = None

        # k → True/False; populated when a ClusterResult is set
        self._cluster_visibility: Dict[int, bool] = {}

        # Index of the currently highlighted point (gold ring)
        self._selected_idx: Optional[int] = None

        # Currently active axes (Axes3D in 3-D mode, Axes in 2-D mode).
        # None means the next refresh_plot / _draw_empty must create it fresh.
        self._current_ax: Optional[Any] = None

        # Whether the widget is currently in 2-D mode
        self._2d_mode: bool = False

        # Cluster boundary style: "hull" (convex hull) or "ellipsoid" (3σ covariance)
        self._boundary_mode: str = "hull"

        # Coordinate arrays parallel to _data_points; updated in refresh_plot
        self._hover_xs: np.ndarray = np.array([])
        self._hover_ys: np.ndarray = np.array([])
        self._hover_zs: np.ndarray = np.array([])

        self._build_ui()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        # ---- Axis selectors ----
        selector_row = QHBoxLayout()
        selector_row.setSpacing(6)

        self._axis_combos: Dict[str, QComboBox] = {}
        for axis, default_idx in (("X", 0), ("Y", 1), ("Z", 2)):
            lbl = QLabel(f"  {axis} axis:")
            if axis == "Z":
                self._z_label = lbl       # kept so we can grey it in 2-D mode
            selector_row.addWidget(lbl)
            combo = QComboBox()
            combo.addItems(FEATURE_NAMES)
            combo.setCurrentIndex(default_idx)
            # Ensure the combo box is wide enough for feature names up to
            # ~20 characters without truncation.
            combo.setMinimumContentsLength(20)
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            combo.currentIndexChanged.connect(self.refresh_plot)
            self._axis_combos[axis] = combo
            selector_row.addWidget(combo)

        # ---- 2-D / 3-D toggle ----
        selector_row.addSpacing(16)
        self._2d_check = QCheckBox("  Flat (2D)")
        self._2d_check.setToolTip(
            "Disable the Z axis and display a flat 2-D scatter plot.\n"
            "Cluster colours, hulls and selection all still work."
        )
        self._2d_check.toggled.connect(self._on_2d_toggle)
        selector_row.addWidget(self._2d_check)

        # ---- Cluster boundary style ----
        selector_row.addSpacing(16)
        selector_row.addWidget(QLabel("  Boundary:"))
        self._boundary_combo = QComboBox()
        self._boundary_combo.addItems(["Convex Hull", "3σ Covariance"])
        self._boundary_combo.setToolTip(
            "Convex Hull — draws the tightest polygon/polyhedron around each cluster.\n"
            "3σ Covariance — draws an ellipse (2D) or ellipsoid (3D) centred on the\n"
            "cluster mean, sized so that 3 standard deviations along each principal\n"
            "axis form the boundary.  More useful for small or sparse clusters."
        )
        self._boundary_combo.currentIndexChanged.connect(self._on_boundary_mode_changed)
        selector_row.addWidget(self._boundary_combo)

        selector_row.addStretch()
        root.addLayout(selector_row)

        # ---- Matplotlib canvas + navigation toolbar ----
        self._figure = Figure(figsize=(7, 5), tight_layout=True)
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._toolbar = NavigationToolbar2QT(self._canvas, self)

        root.addWidget(self._toolbar)
        root.addWidget(self._canvas, stretch=1)

        # Hover handler connected once; reads _current_ax + stored arrays
        self._canvas.mpl_connect("motion_notify_event", self._on_hover)

        self._draw_empty()

    # ------------------------------------------------------------------
    # Public update interface
    # ------------------------------------------------------------------

    def update_feature_names(self, names: List[str]) -> None:
        """
        Repopulate the axis combo boxes with a new set of feature names.

        Call this once before :py:meth:`set_data` whenever the feature space
        changes (e.g. after loading a CSV with different columns than the
        previous data set).  Signals are blocked during the update so no
        spurious ``refresh_plot`` calls are triggered.
        """
        for combo in self._axis_combos.values():
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(names)
            combo.blockSignals(False)

        # Set default axis assignments: X→0, Y→1, Z→2 (clamped to available)
        n = len(names)
        for axis, default_idx in (("X", 0), ("Y", 1), ("Z", 2)):
            combo = self._axis_combos[axis]
            combo.blockSignals(True)
            combo.setCurrentIndex(min(default_idx, n - 1))
            combo.blockSignals(False)

        # Force axes recreation — the data space has changed
        self._current_ax = None

    def set_data(self, data_points: List[DataPoint]) -> None:
        """Replace the current data set and redraw without cluster colouring."""
        self._data_points = data_points
        self._cluster_result = None
        self._cluster_visibility = {}
        self._selected_idx = None
        self.refresh_plot()

    def set_cluster_result(self, result: ClusterResult) -> None:
        """Apply cluster labels to the existing data and redraw."""
        self._cluster_result = result
        # Reset every cluster to fully visible when a new result arrives
        self._cluster_visibility = {k: True for k in range(result.n_clusters)}
        self.refresh_plot()

    def set_cluster_visibility(self, k: int, visible: bool) -> None:
        """
        Show or hide cluster *k*.

        Hidden clusters are still rendered as faint grey points so their
        positions remain visible, but their colour, convex hull and legend
        entry are suppressed.
        """
        self._cluster_visibility[k] = visible
        self.refresh_plot()

    def select_point(self, idx: int) -> None:
        """Highlight the data point at *idx* with a gold ring and redraw."""
        self._selected_idx = idx
        self.refresh_plot()

    def deselect_point(self) -> None:
        """Remove the selection highlight and redraw."""
        self._selected_idx = None
        if self._data_points:
            self.refresh_plot()

    def clear(self) -> None:
        """Remove all data and reset to an empty plot."""
        self._data_points = []
        self._cluster_result = None
        self._cluster_visibility = {}
        self._selected_idx = None
        self._draw_empty()

    # ------------------------------------------------------------------
    # Mode toggle
    # ------------------------------------------------------------------

    def _on_2d_toggle(self, checked: bool) -> None:
        """Switch between 2-D and 3-D rendering modes."""
        self._2d_mode = checked
        # Grey out the Z-axis controls — they have no effect in 2-D mode
        self._z_label.setEnabled(not checked)
        self._axis_combos["Z"].setEnabled(not checked)
        # Force axes recreation: the new mode needs a different subplot type
        self._current_ax = None
        self.refresh_plot()

    def _on_boundary_mode_changed(self, index: int) -> None:
        """Switch cluster boundary display between convex hull and 3σ ellipsoid."""
        self._boundary_mode = "hull" if index == 0 else "ellipsoid"
        self.refresh_plot()

    # ------------------------------------------------------------------
    # Core rendering
    # ------------------------------------------------------------------

    def refresh_plot(self) -> None:
        """
        Completely redraw the plot from stored state.

        In 3-D mode the same ``Axes3D`` object is reused (via ``ax.cla()``)
        so the user's rotation and zoom are never disturbed.  In 2-D mode
        the axes are similarly reused; matplotlib auto-scales to show all
        data after each incremental update.
        """
        QToolTip.hideText()

        if not self._data_points:
            self._draw_empty()
            return

        x_feat = self._axis_combos["X"].currentText()
        y_feat = self._axis_combos["Y"].currentText()
        z_feat = self._axis_combos["Z"].currentText()

        xs = np.array([dp.features[x_feat] for dp in self._data_points])
        ys = np.array([dp.features[y_feat] for dp in self._data_points])
        zs = np.array([dp.features[z_feat] for dp in self._data_points])

        # Store for hover handler
        self._hover_xs, self._hover_ys, self._hover_zs = xs, ys, zs

        # ---- Reuse or create the axes ----
        if self._current_ax is None:
            self._figure.clear()
            if self._2d_mode:
                ax = self._figure.add_subplot(111)
            else:
                ax = self._figure.add_subplot(111, projection="3d")
                ax.view_init(elev=_DEFAULT_ELEV, azim=_DEFAULT_AZIM)
                ax._dist = _DEFAULT_DIST
            self._current_ax = ax
        else:
            ax = self._current_ax
            # cla() clears all artists/labels/legend while leaving
            # elev/azim/_dist (3-D) and axis limits (2-D auto-scale) intact.
            ax.cla()

        # ---- Draw content ----
        if self._cluster_result is not None:
            self._draw_clustered(ax, xs, ys, zs)
            n_outliers = int((self._cluster_result.labels == -1).sum())
            ax.set_title(
                f"k = {self._cluster_result.n_clusters} cluster(s)"
                f"  |  {n_outliers} outlier(s) excluded"
                f"  |  fitted on: {', '.join(self._cluster_result.feature_names)}"
            )
        else:
            self._draw_plain(ax, xs, ys, zs)
            ax.set_title(f"Data points  (n = {len(self._data_points)})")

        ax.set_xlabel(x_feat, labelpad=8)
        ax.set_ylabel(y_feat, labelpad=8)
        if not self._2d_mode:
            ax.set_zlabel(z_feat, labelpad=8)

        # Selection highlight drawn last so it sits on top of everything
        self._draw_highlight(ax, x_feat, y_feat, z_feat)

        if self._2d_mode:
            ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

        self._canvas.draw_idle()

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------

    def _draw_plain(self, ax: Any, xs, ys, zs) -> None:
        """Scatter all points in a uniform colour (no cluster labels yet)."""
        if self._2d_mode:
            ax.scatter(xs, ys, c="steelblue", s=40, alpha=0.75)
        else:
            ax.scatter(xs, ys, zs, c="steelblue", s=40, alpha=0.75, depthshade=True)

    def _draw_clustered(self, ax: Any, xs, ys, zs) -> None:
        """
        Render the full cluster view in either 2-D or 3-D.

        * **Visible** clusters: distinct colour, convex-hull boundary, legend.
        * **Hidden** clusters: faint neutral grey points, no hull, no legend.
        * **Outliers**: grey × markers (always shown).
        """
        result = self._cluster_result
        palette = cluster_palette(result.n_clusters)
        is2d = self._2d_mode

        for k in range(result.n_clusters):
            mask = result.labels == k
            if not mask.any():
                continue

            if self._cluster_visibility.get(k, True):
                # --- Visible: full treatment ---
                if is2d:
                    ax.scatter(
                        xs[mask], ys[mask],
                        color=palette[k], s=40, alpha=0.88,
                        label=f"Cluster {k}  (n={mask.sum()})",
                    )
                    pts = np.column_stack([xs[mask], ys[mask]])
                else:
                    ax.scatter(
                        xs[mask], ys[mask], zs[mask],
                        color=palette[k], s=40, alpha=0.88,
                        label=f"Cluster {k}  (n={mask.sum()})",
                        depthshade=True,
                    )
                    pts = np.column_stack([xs[mask], ys[mask], zs[mask]])

                # Dispatch to whichever boundary style is active
                if self._boundary_mode == "hull":
                    self._draw_convex_hull(ax, pts, palette[k])
                else:
                    self._draw_covariance_boundary(ax, pts, palette[k])
            else:
                # --- Hidden: faint grey, no hull, no legend entry ---
                if is2d:
                    ax.scatter(
                        xs[mask], ys[mask],
                        color=_HIDDEN_COLOR, s=_HIDDEN_SIZE,
                    )
                else:
                    ax.scatter(
                        xs[mask], ys[mask], zs[mask],
                        color=_HIDDEN_COLOR, s=_HIDDEN_SIZE,
                        depthshade=True,
                    )

        # Outliers are always rendered regardless of visibility settings
        outlier_mask = result.labels == -1
        if outlier_mask.any():
            label = f"Outliers  (n={outlier_mask.sum()})"
            if is2d:
                ax.scatter(
                    xs[outlier_mask], ys[outlier_mask],
                    color=_OUTLIER_COLOR, s=60, marker="x",
                    linewidths=1.8, alpha=0.9,
                    label=label, zorder=5,
                )
            else:
                ax.scatter(
                    xs[outlier_mask], ys[outlier_mask], zs[outlier_mask],
                    color=_OUTLIER_COLOR, s=60, marker="x",
                    linewidths=1.8, alpha=0.9,
                    label=label, depthshade=False, zorder=5,
                )

        ax.legend(loc="upper left", fontsize=8)

    def _draw_convex_hull(
        self,
        ax: Any,
        points: np.ndarray,
        color: np.ndarray,
    ) -> None:
        """
        Draw a transparent convex-hull boundary around *points*.

        * 3-D mode: triangulated mesh via ``Poly3DCollection`` (needs ≥ 4 pts).
        * 2-D mode: filled ``Polygon`` patch (needs ≥ 3 pts).
        """
        if self._2d_mode:
            if len(points) < 3:
                return
            try:
                hull = ConvexHull(points)
            except QhullError:
                return
            patch = MplPolygon(
                points[hull.vertices],
                closed=True,
                facecolor=(*color[:3], _HULL_FACE_ALPHA),
                edgecolor=(*color[:3], _HULL_EDGE_ALPHA),
                linewidth=0.8,
                zorder=1,
            )
            ax.add_patch(patch)
        else:
            if len(points) < 4:
                return
            try:
                hull = ConvexHull(points)
            except QhullError:
                return
            triangles = [points[simplex] for simplex in hull.simplices]
            poly = Poly3DCollection(triangles, zsort="average")
            poly.set_facecolor((*color[:3], _HULL_FACE_ALPHA))
            poly.set_edgecolor((*color[:3], _HULL_EDGE_ALPHA))
            poly.set_linewidth(0.5)
            ax.add_collection3d(poly)

    # ------------------------------------------------------------------
    # 3-sigma covariance boundary
    # ------------------------------------------------------------------

    def _draw_covariance_boundary(
        self,
        ax: Any,
        points: np.ndarray,
        color: np.ndarray,
    ) -> None:
        """Dispatch to the 2-D ellipse or 3-D ellipsoid renderer."""
        if self._2d_mode:
            self._draw_ellipse_2d(ax, points, color)
        else:
            self._draw_ellipsoid_3d(ax, points, color)

    def _draw_ellipse_2d(
        self,
        ax: Any,
        points: np.ndarray,   # shape (n, 2)
        color: np.ndarray,
    ) -> None:
        """
        Overlay a 3-sigma covariance ellipse on a 2-D axes.

        The ellipse is centred on the cluster mean.  Its axes are aligned with
        the eigenvectors of the 2×2 covariance matrix, and its semi-axis
        lengths equal 3 × √eigenvalue along each principal direction.

        Requires ≥ 3 points so the covariance matrix is non-degenerate.
        """
        if len(points) < 3:
            return

        mean = points.mean(axis=0)
        cov  = np.cov(points.T)            # (2, 2)

        try:
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
        except np.linalg.LinAlgError:
            return

        # Guard against near-zero / negative eigenvalues (numerical noise)
        eigenvalues = np.maximum(eigenvalues, 1e-12)

        # eigh returns eigenvalues in ascending order;
        # eigenvalues[1] is the larger → major axis
        major_semi = 3.0 * np.sqrt(eigenvalues[1])
        minor_semi = 3.0 * np.sqrt(eigenvalues[0])
        angle_deg  = np.degrees(
            np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1])
        )

        ellipse = MplEllipse(
            xy=mean,
            width=2.0 * major_semi,
            height=2.0 * minor_semi,
            angle=angle_deg,
            facecolor=(*color[:3], _ELLIPSOID_FACE_ALPHA),
            edgecolor=(*color[:3], _ELLIPSOID_EDGE_ALPHA),
            linewidth=1.2,
            linestyle="--",
            zorder=1,
        )
        ax.add_patch(ellipse)

    def _draw_ellipsoid_3d(
        self,
        ax: Any,
        points: np.ndarray,   # shape (n, 3)
        color: np.ndarray,
    ) -> None:
        """
        Overlay a 3-sigma covariance ellipsoid on a 3-D axes.

        The ellipsoid is constructed by:
          1. Computing the mean μ and 3×3 covariance Σ of the cluster points.
          2. Eigen-decomposing Σ = V diag(λ) Vᵀ to get principal axes and
             their variances.
          3. Mapping a unit sphere through the transform
             x = μ + V · diag(3√λ) · s,   s ∈ unit sphere.

        Rendered as a semi-transparent surface with a sparse wireframe overlay
        to indicate the ellipsoid shape without obscuring the scatter points.

        Requires ≥ 4 points so the 3-D covariance matrix is non-degenerate.
        """
        if len(points) < 4:
            return

        mean = points.mean(axis=0)
        cov  = np.cov(points.T)            # (3, 3)

        try:
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
        except np.linalg.LinAlgError:
            return

        eigenvalues = np.maximum(eigenvalues, 1e-12)
        radii = 3.0 * np.sqrt(eigenvalues)  # semi-axes lengths

        # ---- Parametric unit sphere ----
        u = np.linspace(0, 2 * np.pi, 36)
        v = np.linspace(0,     np.pi, 18)
        xs = np.outer(np.cos(u), np.sin(v))   # (36, 18)
        ys = np.outer(np.sin(u), np.sin(v))
        zs = np.outer(np.ones_like(u), np.cos(v))

        # ---- Stretch + rotate + translate to ellipsoid ----
        # sphere_pts: (3, N)
        sphere_pts = np.stack([xs.ravel(), ys.ravel(), zs.ravel()])
        ell_pts    = eigenvectors @ (radii[:, None] * sphere_pts)   # (3, N)
        ell_pts   += mean[:, None]

        xe = ell_pts[0].reshape(xs.shape)
        ye = ell_pts[1].reshape(ys.shape)
        ze = ell_pts[2].reshape(zs.shape)

        rgb = tuple(color[:3])

        # Semi-transparent filled surface
        ax.plot_surface(
            xe, ye, ze,
            color=rgb,
            alpha=_ELLIPSOID_FACE_ALPHA,
            linewidth=0,
            antialiased=False,
            shade=False,
        )
        # Sparse wireframe outline for shape clarity
        ax.plot_wireframe(
            xe, ye, ze,
            rstride=6, cstride=6,
            color=rgb,
            alpha=_ELLIPSOID_EDGE_ALPHA,
            linewidth=0.5,
        )

    def _draw_highlight(
        self, ax: Any, x_feat: str, y_feat: str, z_feat: str
    ) -> None:
        """Draw a two-ring gold selection indicator around the selected point."""
        if self._selected_idx is None or self._selected_idx >= len(self._data_points):
            return

        dp = self._data_points[self._selected_idx]
        sx = dp.features[x_feat]
        sy = dp.features[y_feat]
        sz = dp.features[z_feat]

        if self._2d_mode:
            # Outer dark ring for contrast
            ax.scatter(
                [sx], [sy],
                marker="o", s=340,
                facecolors="none", edgecolors="#111111", linewidths=4.5,
                zorder=8,
            )
            # Inner gold ring
            ax.scatter(
                [sx], [sy],
                marker="o", s=260,
                facecolors="none", edgecolors="#FFD700", linewidths=2.8,
                zorder=9,
            )
        else:
            # Outer dark ring
            ax.scatter(
                [sx], [sy], [sz],
                marker="o", s=340,
                facecolors="none", edgecolors="#111111", linewidths=4.5,
                zorder=8, depthshade=False,
            )
            # Inner gold ring
            ax.scatter(
                [sx], [sy], [sz],
                marker="o", s=260,
                facecolors="none", edgecolors="#FFD700", linewidths=2.8,
                zorder=9, depthshade=False,
            )

    def _draw_empty(self) -> None:
        """Render a blank axes with a placeholder message."""
        self._current_ax = None
        self._hover_xs = self._hover_ys = self._hover_zs = np.array([])

        self._figure.clear()
        if self._2d_mode:
            ax = self._figure.add_subplot(111)
            ax.set_xlabel("—")
            ax.set_ylabel("—")
        else:
            ax = self._figure.add_subplot(111, projection="3d")
            ax.set_xlabel("—")
            ax.set_ylabel("—")
            ax.set_zlabel("—")
        ax.set_title("No data loaded — use  Load Folder  or  Demo Data  to begin")
        self._canvas.draw_idle()

    # ------------------------------------------------------------------
    # Hover tooltip
    # ------------------------------------------------------------------

    def _on_hover(self, event) -> None:
        """
        Show a ``QToolTip`` near the cursor when hovering close to a data point.

        Suppressed while any mouse button is held (the user is rotating or
        panning and the projection is in flux).
        """
        ax = self._current_ax

        if (
            ax is None
            or len(self._hover_xs) == 0
            or event.inaxes != ax
            or event.button is not None       # rotating / panning
        ):
            QToolTip.hideText()
            return

        # Project data coords → 2-D display pixels
        try:
            if self._2d_mode:
                # Direct data→display transform — no 3-D projection needed
                pts_disp = ax.transData.transform(
                    np.column_stack([self._hover_xs, self._hover_ys])
                )
            else:
                xs2d, ys2d, _ = _proj3d.proj_transform(
                    self._hover_xs, self._hover_ys, self._hover_zs,
                    ax.get_proj(),
                )
                pts_disp = ax.transData.transform(np.column_stack([xs2d, ys2d]))
        except Exception:
            QToolTip.hideText()
            return

        mouse_disp = np.array([event.x, event.y])
        screen_dists = np.linalg.norm(pts_disp - mouse_disp, axis=1)
        nearest_idx = int(np.argmin(screen_dists))

        if screen_dists[nearest_idx] > _HOVER_THRESHOLD_PX:
            QToolTip.hideText()
            return

        dp = self._data_points[nearest_idx]
        x_feat = self._axis_combos["X"].currentText()
        y_feat = self._axis_combos["Y"].currentText()
        z_feat = self._axis_combos["Z"].currentText()

        if self._2d_mode:
            tip = (
                f"File: {dp.filename}\n"
                f"{x_feat}: {dp.features[x_feat]:.4f}\n"
                f"{y_feat}: {dp.features[y_feat]:.4f}"
            )
        else:
            tip = (
                f"File: {dp.filename}\n"
                f"{x_feat}: {dp.features[x_feat]:.4f}\n"
                f"{y_feat}: {dp.features[y_feat]:.4f}\n"
                f"{z_feat}: {dp.features[z_feat]:.4f}"
            )

        # matplotlib: bottom-left origin → Qt: top-left origin
        canvas_pt = QPoint(int(event.x), int(self._canvas.height() - event.y))
        QToolTip.showText(self._canvas.mapToGlobal(canvas_pt), tip, self._canvas)
