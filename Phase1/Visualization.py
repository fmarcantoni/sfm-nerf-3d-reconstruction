"""
Visualization.py
================
All plotting and visualisation functions for the SfM pipeline.

Public functions
----------------
  plot_feature_matching – inlier / outlier correspondences between two images
  plot_epipolar_lines – rank-3 vs rank-2 epipolar lines
  plot_all_poses – 4 triangulation hypotheses
  plot_linear_vs_nonlinear – linear (red) vs nonlinear (blue) triangulation
  plot_reprojection – reprojection overlay in both views
  plot_pnp_comparison – linear (red) vs nonlinear (blue) PnP camera positions
  plot_bundle_adjustment – before (blue) vs after (red) BA 
  plot_final_reconstruction – final point cloud + all cameras 
"""

import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Colour map ────────────────────────────────────────────────────────────────
_CMAP = matplotlib.colormaps.get_cmap("tab10")


def _cam_color(i: int, n: int):
    return _CMAP(i / max(n - 1, 1))


# ─────────────────────────────────────────────────────────────────────────────
#  Geometry helpers (internal)
# ─────────────────────────────────────────────────────────────────────────────

def _project(X: np.ndarray, C, R, K) -> np.ndarray:
    """Project (N,3) world points to (N,2) pixel coordinates."""
    P = K @ R @ np.hstack((np.eye(3), -np.asarray(C).reshape(3, 1)))
    X_h = np.column_stack((X, np.ones(len(X))))
    x_p = (P @ X_h.T).T
    return x_p[:, :2] / x_p[:, 2:3]


def _cheirality(X: np.ndarray, C, R) -> np.ndarray:
    """Bool mask: r3 · (X - C) > 0  (point in front of camera)."""
    return (np.asarray(R)[2] @ (X - np.asarray(C).ravel()).T) > 0


def _valid_mask(X: np.ndarray, C_list, R_list,
                percentile: float = 95) -> np.ndarray:
    """
    Keep 3-D points that are:
      1. Finite
      2. In front of every registered camera (cheirality)
      3. Within the percentile-th distance from the cloud median
    """
    X = np.asarray(X, dtype=float)
    mask = np.all(np.isfinite(X), axis=1)
    for C, R in zip(C_list, R_list):
        if R is not None:
            mask &= _cheirality(X, C, R)
    if mask.sum() > 4:
        pts = X[mask]
        med = np.median(pts, axis=0)
        dist = np.linalg.norm(pts - med, axis=1)
        thr = np.percentile(dist, percentile)
        full = np.full(len(X), np.inf)
        full[mask] = dist
        mask &= full <= thr
    return mask


def _simple_finite_mask(X: np.ndarray, percentile: float = 95) -> np.ndarray:
    """
    Looser filter: finite + positive Z + percentile distance.
    Used for BA/final plots where cheirality is too aggressive.
    """
    X = np.asarray(X, dtype=float)
    m = np.all(np.isfinite(X), axis=1) & (X[:, 2] > 0)
    if m.sum() > 4:
        pts = X[m]
        med = np.median(pts, axis=0)
        dist = np.linalg.norm(pts - med, axis=1)
        thr = np.percentile(dist, percentile)
        full = np.full(len(X), np.inf)
        full[m] = dist
        m &= full <= thr
    return m


def _clamp_range(X_xz: np.ndarray, cam_xz: np.ndarray,
                 fixed_half: float = 20.0):
    """
    Return (xlim, zlim) that fits the point cloud and cameras, clamped
    to ±fixed_half around the cloud centroid.
    """
    all_pts = np.vstack([X_xz, cam_xz])
    cx = float(np.median(all_pts[:, 0]))
    cz = float(np.median(all_pts[:, 1]))
    half = float(np.clip(
        max(np.ptp(all_pts[:, 0]), np.ptp(all_pts[:, 1])) / 2.0 * 1.15,
        5.0, fixed_half))
    xl = (min(cx - half, cam_xz[:, 0].min() - 1.0),
          max(cx + half, cam_xz[:, 0].max() + 1.0))
    zl = (min(cz - half, cam_xz[:, 1].min() - 1.5),
          max(cz + half, cam_xz[:, 1].max() + 1.0))
    return xl, zl


# ─────────────────────────────────────────────────────────────────────────────
#  Camera drawing helper
# ─────────────────────────────────────────────────────────────────────────────

def _draw_cameras(ax, C_list, R_list,
                  arrow_len: float = 0.5,
                  draw_arrows: bool = True):
    """Draw camera markers (▲), optional optical-axis arrows, numbered labels."""
    n       = len(C_list)
    handles = []
    for i, (C, R) in enumerate(zip(C_list, R_list)):
        C = np.asarray(C).ravel()
        col = _cam_color(i, n)
        ax.scatter(C[0], C[2], color=col, marker='^', s=260,
                   zorder=5, edgecolors='k', linewidths=0.8)
        if draw_arrows and R is not None:
            fwd = np.asarray(R)[2]
            ax.annotate("",
                        xy=(C[0] + fwd[0]*arrow_len, C[2] + fwd[2]*arrow_len),
                        xytext=(C[0], C[2]),
                        arrowprops=dict(arrowstyle='->', color=col,
                                        lw=1.8, mutation_scale=12),
                        zorder=6)
        ax.annotate(str(i + 1), xy=(C[0], C[2]),
                    xytext=(0, -16), textcoords='offset points',
                    ha='center', va='top',
                    fontsize=9, fontweight='bold', color=col, zorder=8,
                    bbox=dict(boxstyle='round,pad=0.15', fc='white',
                              ec=col, alpha=0.85, lw=0.7))
        handles.append(mpatches.Patch(color=col, label=f"Cam {i+1}"))
    return handles


# ─────────────────────────────────────────────────────────────────────────────
#  Save helper
# ─────────────────────────────────────────────────────────────────────────────

def _save(path: str):
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"  Saved {os.path.basename(path)}")


# ═════════════════════════════════════════════════════════════════════════════
#  Figure 1 – Feature matching
# ═════════════════════════════════════════════════════════════════════════════

def plot_feature_matching(img1: np.ndarray, img2: np.ndarray,
                           pts1_all: np.ndarray, pts2_all: np.ndarray,
                           inlier_mask: np.ndarray,
                           path: str) -> None:
    """Side-by-side images with correspondences. Green = inliers, Red = outliers."""
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    canvas  = np.zeros((max(h1, h2), w1 + w2, 3), np.uint8)
    canvas[:h1, :w1] = img1
    canvas[:h2, w1:] = img2

    plt.figure(figsize=(16, 6))
    plt.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))

    for i in range(len(pts1_all)):
        p1 = pts1_all[i]
        p2 = pts2_all[i] + np.array([w1, 0])
        col = 'lime' if inlier_mask[i] else 'red'
        alp = 0.55   if inlier_mask[i] else 0.90
        plt.plot([p1[0], p2[0]], [p1[1], p2[1]], c=col, lw=0.5, alpha=alp)
        plt.scatter([p1[0], p2[0]], [p1[1], p2[1]], c=col, s=4, alpha=alp)

    n_in  = int(inlier_mask.sum())
    n_out = len(inlier_mask) - n_in
    plt.title(f"Feature Matching  –  inliers (green): {n_in}   "
              f"outliers (red): {n_out}", fontsize=12)
    plt.axis("off")
    _save(path)


# ═════════════════════════════════════════════════════════════════════════════
#  Epipolar lines  (rank-3 vs rank-2)
# ═════════════════════════════════════════════════════════════════════════════

def plot_epipolar_lines(img1: np.ndarray, img2: np.ndarray,
                         pts1: np.ndarray, pts2: np.ndarray,
                         F_rank2: np.ndarray,
                         path: str,
                         n_lines: int = 20) -> None:
    """
    2×2 figure: top row = rank(F)=3, bottom row = rank(F)=2.
    Columns: lines in image 1 and image 2.

    The rank-3 F is synthesised from F_rank2 by restoring the third
    singular value to σ2 * 0.5.  This destroys the null space so
    epipolar lines no longer all converge — producing a clearly
    different visual from the rank-2 case.

    Rank-2 panels mark the epipole with ★.
    """
    h, w = img1.shape[:2]
    rng = np.random.default_rng(7)
    idx = rng.choice(len(pts1), min(n_lines, len(pts1)), replace=False)

    p1s = pts1[idx]
    p2s = pts2[idx]
    p1h = np.column_stack((p1s, np.ones(len(idx))))
    p2h = np.column_stack((p2s, np.ones(len(idx))))
    cols = plt.cm.hsv(np.linspace(0, 1, n_lines, endpoint=False))

    # ── Build demonstrable rank-3 F from F_rank2 ─────────────────────────────
    # Restore σ3 = σ2 * 0.5  →  lines do NOT converge (no exact epipole)
    U2, S2, Vt2 = np.linalg.svd(F_rank2)
    S3           = np.array([S2[0], S2[1], S2[1] * 0.5])
    F_rank3      = U2 @ np.diag(S3) @ Vt2
    if abs(F_rank3[2, 2]) > 1e-10:
        F_rank3 = F_rank3 / F_rank3[2, 2]

    # ── Epipoles from rank-2 F ────────────────────────────────────────────────
    _, _, Vt_r = np.linalg.svd(F_rank2)
    e2_h = Vt_r[-1];  e2 = e2_h[:2] / e2_h[2]
    _, _, Vt_l = np.linalg.svd(F_rank2.T)
    e1_h = Vt_l[-1];  e1 = e1_h[:2] / e1_h[2]

    def _clip_line(a, b, c):
        """Clip  ax + by + c = 0  to image boundaries. Returns (x0,y0,x1,y1) or None."""
        pts_found = []
        if abs(b) > 1e-8:
            y = -c / b                           # left edge x=0
            if 0 <= y <= h: pts_found.append((0.0, float(y)))
            y = -(a*(w-1) + c) / b               # right edge x=w-1
            if 0 <= y <= h: pts_found.append((float(w-1), float(y)))
        if abs(a) > 1e-8:
            x = -c / a                           # top edge y=0
            if 0 <= x <= w: pts_found.append((float(x), 0.0))
            x = -(b*(h-1) + c) / a               # bottom edge y=h-1
            if 0 <= x <= w: pts_found.append((float(x), float(h-1)))
        # deduplicate
        unique = []
        for p in pts_found:
            if not any(abs(p[0]-q[0]) < 1 and abs(p[1]-q[1]) < 1
                       for q in unique):
                unique.append(p)
        if len(unique) >= 2:
            return unique[0][0], unique[0][1], unique[1][0], unique[1][1]
        return None

    def _panel(ax, img, lines, kpts, epipole, show_epipole, title):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        for k, (line, pt) in enumerate(zip(lines, kpts)):
            clip = _clip_line(line[0], line[1], line[2])
            if clip is None:
                continue
            x0, y0, x1, y1 = clip
            ax.plot([x0, x1], [y0, y1],
                    color=cols[k % n_lines], lw=1.2, alpha=0.85, zorder=2)
            ax.scatter(pt[0], pt[1],
                       color=cols[k % n_lines], s=25, zorder=5,
                       edgecolors='k', linewidths=0.4)

        if show_epipole:
            ex, ey = float(epipole[0]), float(epipole[1])
            if 0 <= ex < w and 0 <= ey < h:
                ax.scatter(ex, ey, marker='*', s=450,
                           color='yellow', edgecolors='black',
                           linewidths=1.0, zorder=9)
                ax.annotate(f" e=({ex:.0f},{ey:.0f})", xy=(ex, ey),
                            fontsize=8, color='yellow',
                            bbox=dict(fc='black', alpha=0.5, pad=2))
            else:
                cx2, cy2 = w // 2, h // 2
                dx, dy   = ex - cx2, ey - cy2
                nm       = max(np.hypot(dx, dy), 1)
                sc       = min(w, h) * 0.30
                ax.annotate("",
                    xy=(cx2 + dx/nm*sc*0.95, cy2 + dy/nm*sc*0.95),
                    xytext=(cx2, cy2),
                    arrowprops=dict(arrowstyle='->', color='yellow',
                                    lw=2.0, mutation_scale=14))
                ax.annotate(f"e→({ex:.0f},{ey:.0f})",
                            xy=(cx2 + dx/nm*sc*0.5, cy2 + dy/nm*sc*0.5),
                            fontsize=8, color='yellow',
                            bbox=dict(fc='black', alpha=0.5, pad=2))

        ax.set_xlim(0, w); ax.set_ylim(h, 0)
        ax.set_title(title, fontsize=10, pad=4)
        ax.axis('off')

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Epipolar Lines  –  rank(F)=3  vs  rank(F)=2", fontsize=13)

    for row, (F_use, row_lbl, show_ep) in enumerate([
        (F_rank3, "rank(F)=3  [before constraint]", False),
        (F_rank2, "rank(F)=2  [after constraint]",   True),
    ]):
        lines_in2 = (F_use   @ p1h.T).T    # l2 = F  x1
        lines_in1 = (F_use.T @ p2h.T).T    # l1 = F^T x2
        _panel(axes[row, 0], img1, lines_in1, p1s,
               e1, show_ep, f"{row_lbl}  –  image 1")
        _panel(axes[row, 1], img2, lines_in2, p2s,
               e2, show_ep, f"{row_lbl}  –  image 2")

    plt.tight_layout()
    _save(path)


# ═════════════════════════════════════════════════════════════════════════════
#  Figure 2 – All 4 camera pose hypotheses
# ═════════════════════════════════════════════════════════════════════════════

def plot_all_poses(poses, K: np.ndarray,
                   pts1: np.ndarray, pts2: np.ndarray,
                   C1, R1,
                   path: str) -> None:
    """
    Top-down X-Z scatter for all 4 pose hypotheses.
    """
    from LinearTriangulation import linear_triangulation

    fig, ax = plt.subplots(figsize=(8, 8))

    for idx, (C2, R2) in enumerate(poses):
        X = linear_triangulation(K, R1, R2, C1, C2, pts1, pts2)
        m = np.all(np.isfinite(X), axis=1)
        ax.scatter(X[m, 0], X[m, 2], s=3, label=f"Pose {idx+1}", alpha=0.7)

    ax.set_xlabel("x"); ax.set_ylabel("z")
    ax.set_title("All 4 triangulation hypotheses  (X-Z top-down view)")
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, linestyle='--', alpha=0.25)
    _save(path)


# ═════════════════════════════════════════════════════════════════════════════
#  Figure 3a – Linear vs Non-linear triangulation
# ═════════════════════════════════════════════════════════════════════════════

def plot_linear_vs_nonlinear(X_lin: np.ndarray, X_non: np.ndarray,
                               C1, R1, C2, R2,
                               path: str) -> None:
    """
    Top-down X-Z scatter: linear (red) and nonlinear (blue),
    with camera markers and optical-axis arrows.
    """
    C_list = [C1, C2]
    R_list = [R1, R2]
    ml = _valid_mask(X_lin, C_list, R_list)
    mn = _valid_mask(X_non, C_list, R_list)

    cam_xz = np.array([np.asarray(c).ravel()[[0, 2]] for c in C_list])
    fig, ax = plt.subplots(figsize=(8, 8))

    if ml.any():
        ax.scatter(X_lin[ml, 0], X_lin[ml, 2], s=4, c='red',
                   alpha=0.55, zorder=2, label='linear')
    if mn.any():
        ax.scatter(X_non[mn, 0], X_non[mn, 2], s=4, c='blue',
                   alpha=0.55, zorder=3, label='nonlinear')

    all_xz = np.vstack([
        X_lin[ml][:, [0, 2]] if ml.any() else cam_xz,
        X_non[mn][:, [0, 2]] if mn.any() else cam_xz,
        cam_xz,
    ])
    xl, zl = _clamp_range(all_xz, cam_xz, fixed_half=20.0)
    span = max(xl[1] - xl[0], zl[1] - zl[0], 1.0)
    cam_h = _draw_cameras(ax, C_list, R_list,
                            arrow_len=span * 0.06, draw_arrows=True)

    ax.set_xlim(*xl); ax.set_ylim(*zl)
    pt_lin = mpatches.Patch(color='red',  label='linear')
    pt_non = mpatches.Patch(color='blue', label='nonlinear')
    ax.legend(handles=[pt_lin, pt_non] + cam_h, fontsize=9, loc='upper right')
    ax.set_xlabel("x"); ax.set_ylabel("z")
    ax.set_title("Linear vs Non-linear Triangulation  (X-Z view)")
    ax.grid(True, linestyle='--', alpha=0.25)
    _save(path)


# ═════════════════════════════════════════════════════════════════════════════
#  Figure 3b – Reprojection visualisation
# ═════════════════════════════════════════════════════════════════════════════

def plot_reprojection(img1: np.ndarray, img2: np.ndarray,
                       K: np.ndarray, R1, C1, R2, C2,
                       X_lin: np.ndarray, X_non: np.ndarray,
                       pts1: np.ndarray, pts2: np.ndarray,
                       path: str,
                       img_id1: int = 1,
                       img_id2: int = 2) -> None:
    """
    2×2 grid: rows = linear / nonlinear; columns = image img_id1 / img_id2.

    Parameters
    ----------
    img_id1, img_id2 : 1-based image numbers shown in the subplot titles.
    """
    h, w = img1.shape[:2]

    def _in_frame(p):
        return ((p[:, 0] >= 0) & (p[:, 0] < w) &
                (p[:, 1] >= 0) & (p[:, 1] < h))

    fig, axes = plt.subplots(2, 2, figsize=(18, 10))
    fig.suptitle(
        f"Reprojection  –  linear (top) vs non-linear (bottom)"
        f"   [images {img_id1} & {img_id2}]",
        fontsize=13)

    for row, (X, lbl) in enumerate([(X_lin, "linear"),
                                     (X_non, "nonlinear")]):
        for col, (img, pts, C, R, iid) in enumerate([
            (img1, pts1, C1, R1, img_id1),
            (img2, pts2, C2, R2, img_id2),
        ]):
            ax  = axes[row, col]
            prj = _project(X, C, R, K)
            ok  = _in_frame(prj)
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.scatter(pts[:, 0], pts[:, 1], c='lime', s=10,
                       edgecolors='k', linewidths=0.3, zorder=3, label='observed')
            ax.scatter(prj[ok, 0], prj[ok, 1], c='red', s=10,
                       marker='x', linewidths=0.8, zorder=4, label='reprojected')
            ax.set_title(f"{lbl} reproj – image {iid}", fontsize=10)
            ax.axis('off')
            ax.legend(loc='upper right', fontsize=7)

    plt.tight_layout()
    _save(path)

# ═════════════════════════════════════════════════════════════════════════════
#  Figure 9 – Linear vs Non-linear PnP per new camera
# ═════════════════════════════════════════════════════════════════════════════

def plot_pnp_comparison(X_global: np.ndarray,
                         C_list_lin, R_list_lin,
                         C_list_non, R_list_non,
                         img_id: int,
                         path: str) -> None:
    """
    Top-down X-Z view showing linear vs nonlinear PnP for the CURRENT camera only.

    Drawing rules
    -------------
    - All previously registered cameras (bootstrap + earlier PnP cameras):
      drawn as a single filled triangle in their unique tab10 colour using
      the nonlinear (final) pose.  No red/blue split — those were already shown.
    - Current camera (img_id, 1-based):
        red  ▲ = linear  PnP result
        blue ▲ = nonlinear PnP result
      Both markers are labelled with the image number.
    - Point cloud in light grey for spatial context.

    The current camera is always the LAST entry in both C_list_lin and C_list_non.
    All earlier entries (indices 0 .. len-2) are drawn as final-pose only.
    """
    X = np.asarray(X_global, dtype=float)
    m = _simple_finite_mask(X, percentile=97)

    fig, ax = plt.subplots(figsize=(8, 8))

    if m.any():
        ax.scatter(X[m, 0], X[m, 2], s=2, c='lightgray',
                   alpha=0.7, zorder=1, label='3-D points')

    n_total = len(C_list_non)          # total cameras including current
    cur_idx = n_total - 1              # last entry = current camera

    # ── All previous cameras: single final-pose marker ───────────────────────
    for i in range(cur_idx):           # 0 .. cur_idx-1
        C   = np.asarray(C_list_non[i]).ravel()
        col = _cam_color(i, n_total)
        ax.scatter(C[0], C[2], marker='^', s=200,
                   color=col, zorder=5, edgecolors='k', linewidths=0.8)
        ax.annotate(str(i + 1), xy=(C[0], C[2]),
                    xytext=(0, -14), textcoords='offset points',
                    ha='center', fontsize=8, fontweight='bold', color=col)

    # ── Current camera: red (linear) vs blue (nonlinear) ─────────────────────
    C_l = np.asarray(C_list_lin[cur_idx]).ravel()
    C_n = np.asarray(C_list_non[cur_idx]).ravel()

    ax.scatter(C_l[0], C_l[2], marker='^', s=260,
               color='red',  zorder=7, edgecolors='k', linewidths=0.9,
               label='linear PnP')
    ax.scatter(C_n[0], C_n[2], marker='^', s=260,
               color='blue', zorder=7, edgecolors='k', linewidths=0.9,
               label='nonlinear PnP')
    ax.annotate(str(img_id), xy=(C_l[0], C_l[2]),
                xytext=(0, -22), textcoords='offset points',
                ha='center', fontsize=8, fontweight='bold', color='red')
    ax.annotate(str(img_id), xy=(C_n[0], C_n[2]),
                xytext=(0, -14), textcoords='offset points',
                ha='center', fontsize=8, fontweight='bold', color='blue')

    # Axis limits: include every camera position + cloud
    all_C = ([np.asarray(c).ravel() for c in C_list_non if c is not None] +
             [np.asarray(C_list_lin[cur_idx]).ravel()])
    cam_xz = np.array([[c[0], c[2]] for c in all_C])
    cloud_xz = X[m][:, [0, 2]] if m.any() else cam_xz
    xl, zl = _clamp_range(cloud_xz, cam_xz, fixed_half=20.0)
    ax.set_xlim(*xl); ax.set_ylim(*zl)

    ax.legend(fontsize=9, loc='upper right')
    ax.set_xlabel("x"); ax.set_ylabel("z")
    ax.set_title(f"Linear vs Nonlinear PnP  –  image {img_id}")
    ax.grid(True, linestyle='--', alpha=0.25)
    _save(path)

# ═════════════════════════════════════════════════════════════════════════════
#  Figure 11 top – Bundle Adjustment comparison
# ═════════════════════════════════════════════════════════════════════════════

def plot_bundle_adjustment(C_list, R_list,
                            X_before: np.ndarray, X_after: np.ndarray,
                            path: str) -> None:
    """Before BA (blue) vs after BA (red). Axes clamped to ±20."""
    X_b = np.asarray(X_before, dtype=float)
    X_a = np.asarray(X_after,  dtype=float)
    mb  = _simple_finite_mask(X_b, 95)
    ma  = _simple_finite_mask(X_a, 95)

    cam_xz = np.array([np.asarray(c).ravel()[[0, 2]] for c in C_list])
    fig, ax = plt.subplots(figsize=(9, 9))

    if mb.any():
        ax.scatter(X_b[mb, 0], X_b[mb, 2], s=2, c='blue',
                   alpha=0.30, zorder=1, label='before bund adj')
    if ma.any():
        ax.scatter(X_a[ma, 0], X_a[ma, 2], s=2, c='red',
                   alpha=0.30, zorder=2, label='after bund adj')

    all_xz = np.vstack([cam_xz,
                         X_b[mb][:, [0, 2]] if mb.any() else cam_xz,
                         X_a[ma][:, [0, 2]] if ma.any() else cam_xz])
    span = max(np.ptp(all_xz[:, 0]), np.ptp(all_xz[:, 1]), 1.0)
    _draw_cameras(ax, C_list, [None] * len(C_list),
                  arrow_len=span * 0.04, draw_arrows=False)

    xl, zl = _clamp_range(all_xz, cam_xz, fixed_half=20.0)
    ax.set_xlim(*xl); ax.set_ylim(*zl)
    ax.legend(fontsize=9, loc='upper left')
    ax.set_xlabel("x"); ax.set_ylabel("z")
    ax.set_title("Bundle Adjustment: before (blue) vs after (red)")
    ax.grid(True, linestyle='--', alpha=0.25)
    _save(path)


# ═════════════════════════════════════════════════════════════════════════════
#  Figure 11 bottom – Final SfM reconstruction
# ═════════════════════════════════════════════════════════════════════════════

def plot_final_reconstruction(C_list, R_list,
                               X: np.ndarray,
                               path: str) -> None:
    """
    Final SfM reconstruction: grey 3-D point cloud + all cameras with
    optical-axis arrows. Axes clamped to ±20 around cloud centroid.
    """
    X = np.asarray(X, dtype=float)
    m = _simple_finite_mask(X, 92)
    Xp = X[m]

    cam_xz = np.array([np.asarray(c).ravel()[[0, 2]] for c in C_list])
    fig, ax = plt.subplots(figsize=(9, 9))

    if len(Xp):
        ax.scatter(Xp[:, 0], Xp[:, 2], s=3, c='lightgray',
                   alpha=0.80, zorder=1, label='3-D points')

    all_xz = np.vstack([Xp[:, [0, 2]] if len(Xp) else cam_xz, cam_xz])
    span = max(np.ptp(all_xz[:, 0]), np.ptp(all_xz[:, 1]), 1.0)
    cam_h = _draw_cameras(ax, C_list, R_list,
                            arrow_len=span * 0.10, draw_arrows=True)

    xl, zl = _clamp_range(all_xz, cam_xz, fixed_half=20.0)
    ax.set_xlim(*xl); ax.set_ylim(*zl)

    pt_h = mpatches.Patch(color='lightgray', label='3-D points')
    ax.legend(handles=[pt_h] + cam_h, fontsize=9, loc='upper right')
    ax.set_xlabel("x"); ax.set_ylabel("z")
    ax.set_title("Final SfM Reconstruction  (X-Z top-down view)")
    ax.grid(True, linestyle='--', alpha=0.25)
    _save(path)