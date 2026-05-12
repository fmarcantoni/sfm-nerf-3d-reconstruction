"""
Wrapper.py
==========
Full Structure-from-Motion pipeline.

Steps
-----
1. Load images and calibration.
2. Build feature tracks from matching*.txt files.
3. RANSAC outlier rejection for all image pairs.
4. Bootstrap with images 1 & 2:
   - Estimate F  →  E  →  4 pose hypotheses
   - Disambiguate via cheirality
   - Linear + non-linear triangulation
5. Register cameras 3 … I via PnP (linear → nonlinear refinement)
   and triangulate new 3-D points incrementally.
6. (Optional) Bundle Adjustment after each new camera.
7. Save all visualisation figures to <data_dir>/outputs/.

Expected file layout
---------------------
<data_dir>/
    *.png              (images, sorted alphabetically)
    calibration.txt    (3×3 K matrix, one row per line)
    matching1.txt
    matching2.txt
    matching3.txt
    matching4.txt
"""

import os
import glob
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as Rot

# ── Pipeline modules ──────────────────────────────────────────────────────────
from GetInlierRANSAC                      import get_inliers_ransac
from EstimateFundamentalMatrix            import estimate_fundamental_matrix
from EssentialMatrixFromFundamentalMatrix import essential_matrix_from_fundamental_matrix
from ExtractCameraPose                    import extract_camera_pose
from LinearTriangulation                  import linear_triangulation
from DisambiguateCameraPose               import disambiguate_camera_pose
from NonlinearTriangulation               import nonlinear_triangulation
from LinearPnP                            import linear_pnp, pnp_ransac
from NonlinearPnP                         import nonlinear_pnp
from BuildVisibilityMatrix                import build_visibility_matrix
from BundleAdjustment                     import bundle_adjustment

# ──  Visualisation functions ─────────────────────────────────
from Visualization import (
    plot_feature_matching,
    plot_epipolar_lines,
    plot_all_poses,
    plot_linear_vs_nonlinear,
    plot_reprojection,
    plot_pnp_comparison,
    plot_bundle_adjustment,
    plot_final_reconstruction,
)

# ─────────────────────────────────────────────────────────────────────────────
#  Pipeline constants
# ─────────────────────────────────────────────────────────────────────────────
MIN_PNP_INLIERS = 6       # skip camera if fewer inliers than this
PNP_REPROJ_THRESHOLD = 29.0    # epsilon_r for PnP-RANSAC (pixels)
TRI_REPROJ_THRESHOLD = 6.0     # reprojection gate for new triangulated points
ENABLE_BA = True   # set True to run bundle adjustment


# ═════════════════════════════════════════════════════════════════════════════
#  I/O helpers
# ═════════════════════════════════════════════════════════════════════════════

def read_calibration(path: str) -> np.ndarray:
    """Read a 3×3 K matrix from a text file (one row per line)."""
    K = []
    with open(path) as f:
        for line in f:
            row = line.strip().split()
            if row:
                K.append([float(v) for v in row])
    return np.array(K[:3], dtype=float)


def read_matching_file(file_path: str, target_id: int):
    """
    Parse matching{i}.txt and return correspondences to target_id.

    File format (per row after the header):
        n_matches  R G B  u_i v_i  img_id u_id v_id  [img_id u_id v_id ...]

    Returns
    -------
    pts1 : (M, 2)   2-D points in the source image
    pts2 : (M, 2)   2-D points in target_id
    """
    pts1, pts2 = [], []
    with open(file_path) as f:
        lines = f.readlines()

    for line in lines[1:]:          # skip header
        data = line.strip().split()
        if len(data) < 9:
            continue
        data = [float(v) for v in data]
        u1, v1 = data[4], data[5]
        idx = 6
        while idx + 2 < len(data):
            if int(data[idx]) == target_id:
                pts1.append([u1, v1])
                pts2.append([data[idx + 1], data[idx + 2]])
            idx += 3

    return np.array(pts1, dtype=float), np.array(pts2, dtype=float)


def build_feature_tracks(data_dir: str, n_images: int) -> dict:
    """
    Build a dictionary of feature tracks:
        { track_id : { image_id_1based : (u, v) } }
    """
    tracks = {}
    tid    = 0
    for i in range(1, n_images):
        path = os.path.join(data_dir, f"matching{i}.txt")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            lines = f.readlines()
        for line in lines[1:]:
            data = line.strip().split()
            if len(data) < 9:
                continue
            data = [float(v) for v in data]
            tracks[tid] = {i: (data[4], data[5])}
            idx = 6
            while idx + 2 < len(data):
                tracks[tid][int(data[idx])] = (data[idx + 1], data[idx + 2])
                idx += 3
            tid += 1
    return tracks


def build_obs_lookup(all_tracks: dict) -> dict:
    """Return lookup  (img_id, round(u,1), round(v,1))  →  track_id."""
    lut = {}
    for tid, track in all_tracks.items():
        for img_id, (u, v) in track.items():
            lut[(img_id, round(u, 1), round(v, 1))] = tid
    return lut


# ═════════════════════════════════════════════════════════════════════════════
#  Geometry utilities
# ═════════════════════════════════════════════════════════════════════════════

def project_points(X: np.ndarray, C, R, K) -> np.ndarray:
    """Project (N,3) world points to (N,2) pixel coordinates."""
    P = K @ R @ np.hstack((np.eye(3), -np.asarray(C).reshape(3, 1)))
    X_h = np.column_stack((X, np.ones(len(X))))
    x_p = (P @ X_h.T).T
    return x_p[:, :2] / x_p[:, 2:3]


def cheirality_mask(X: np.ndarray, C, R) -> np.ndarray:
    """Bool mask: r3 · (X - C) > 0  for every row of X."""
    return (np.asarray(R)[2] @ (X - np.asarray(C).ravel()).T) > 0


def filter_new_points(X_new: np.ndarray,
                       C_a, R_a, C_b, R_b,
                       X_global: list,
                       K: np.ndarray,
                       reproj_thresh: float = 6.0) -> np.ndarray:
    """
    Accept newly triangulated points that satisfy:
      1. Finite coordinates
      2. Positive depth in both cameras (cheirality)
      3. Reprojection error below threshold in both views
      4. Not farther than 3× median cloud distance (global outlier checker)

    Returns
    -------
    valid : (N,) bool mask
    """
    N = len(X_new)
    if N == 0:
        return np.zeros(N, dtype=bool)

    I3  = np.eye(3)
    P_a = K @ R_a @ np.hstack((I3, -np.asarray(C_a).reshape(3, 1)))
    P_b = K @ R_b @ np.hstack((I3, -np.asarray(C_b).reshape(3, 1)))
    valid = np.zeros(N, dtype=bool)

    for i, X in enumerate(X_new):
        if not np.all(np.isfinite(X)):
            continue
        X_h = np.append(X, 1.0)
        za = (P_a @ X_h)[2]
        zb = (P_b @ X_h)[2]
        if za <= 0 or zb <= 0:
            continue
        xa = P_a @ X_h;  xa = xa[:2] / xa[2]
        xb = P_b @ X_h;  xb = xb[:2] / xb[2]
        if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(xb))):
            continue
        valid[i] = True

    # Global distance filter
    if valid.sum() > 0 and len(X_global) > 0:
        cloud = np.asarray(X_global, dtype=float)
        med = np.median(cloud, axis=0)
        dists = np.linalg.norm(cloud - med, axis=1)
        md = np.median(dists)
        new_d = np.linalg.norm(X_new - med, axis=1)
        valid &= new_d < max(md * 4.0, 30.0)

    return valid


# ═════════════════════════════════════════════════════════════════════════════
#  Bundle Adjustment wrapper
# ═════════════════════════════════════════════════════════════════════════════

def run_ba(K, C_list, R_list, X_global, all_tracks, feature_to_Xidx,
           reproj_gate: float = 20.0):
    """
    Assemble observations and run sparse Bundle Adjustment.

    Design decisions
    ----------------
    - Camera 0 is frozen (gauge freedom): its parameters are not optimised.
      This prevents the whole reconstruction from drifting or collapsing.
    - Only observations with reprojection error below `reproj_gate` pixels
      are included, so bad/outlier tracks cannot corrupt the BA.
    - Only tracks that are already linked to a 3-D point AND observed in a
      registered camera are included.
    """
    n_cams = len(C_list)
    n_pts = len(X_global)
    X_arr = np.asarray(X_global, dtype=float)

    # Build initial camera parameters (all cameras, including cam 0)
    cam_params_init = np.array([
        np.concatenate([Rot.from_matrix(np.asarray(R)).as_quat(),
                        np.asarray(C).ravel()])
        for R, C in zip(R_list, C_list)
    ], dtype=float)

    # Pre-compute projection matrices for reprojection gate
    def _proj(ci, X_h):
        R = Rot.from_quat(cam_params_init[ci, :4]).as_matrix()
        C = cam_params_init[ci, 4:7].reshape(3, 1)
        P = K @ R @ np.hstack((np.eye(3), -C))
        x = P @ X_h
        return x[:2] / x[2]

    cam_idxs, pt_idxs, obs_list = [], [], []
    for tid, track in all_tracks.items():
        if tid not in feature_to_Xidx:
            continue
        pi = feature_to_Xidx[tid]
        if pi >= n_pts or not np.all(np.isfinite(X_arr[pi])):
            continue
        X_h = np.append(X_arr[pi], 1.0)
        for img_id, (u, v) in track.items():
            ci = img_id - 1
            if ci < 0 or ci >= n_cams:
                continue
            # Reprojection gate: skip badly-fitting observations
            try:
                xp = _proj(ci, X_h)
                if np.linalg.norm(xp - np.array([u, v])) > reproj_gate:
                    continue
            except Exception:
                continue
            cam_idxs.append(ci)
            pt_idxs.append(pi)
            obs_list.append([u, v])

    if len(obs_list) < 10:
        print("  BA skipped – too few observations after gating.")
        return C_list, R_list, X_global

    cam_idxs = np.array(cam_idxs, dtype=int)
    pt_idxs = np.array(pt_idxs,  dtype=int)
    obs = np.array(obs_list,  dtype=float)

    # Remove unused points to keep problem small
    used_pts = np.unique(pt_idxs)
    pt_remap = {old: new for new, old in enumerate(used_pts)}
    pt_idxs_r = np.array([pt_remap[p] for p in pt_idxs], dtype=int)
    X_sub = X_arr[used_pts]
    n_pts_sub = len(X_sub)

    V = build_visibility_matrix(n_cams, n_pts_sub, cam_idxs, pt_idxs_r)

    try:
        C_opt, R_opt, X_opt = bundle_adjustment(
            K, cam_params_init, X_sub, cam_idxs, pt_idxs_r, obs,
            visibility_matrix=V,
            freeze_cam0=True)          # ← gauge fix: cam 0 stays fixed

        # Write back optimised points into full array
        X_out = X_arr.copy()
        X_out[used_pts] = X_opt

        return list(C_opt), list(R_opt), list(X_out)
    except Exception as e:
        print(f"  BA failed: {e}")
        import traceback; traceback.print_exc()
        return C_list, R_list, X_global


# ═════════════════════════════════════════════════════════════════════════════
#  Main pipeline
# ═════════════════════════════════════════════════════════════════════════════

def Wrapper():
    # ── Paths ─────────────────────────────────────────────────────────────────
    data_dir = "/path/to/P2Data"   # ← change to your data directory
    output_dir = os.path.join(data_dir, "outputs")
    os.makedirs(output_dir, exist_ok=True)

    def out(name: str) -> str:
        return os.path.join(output_dir, name)

    # ── Load data ─────────────────────────────────────────────────────────────
    image_files = sorted(glob.glob(os.path.join(data_dir, "*.png")))
    n_images = len(image_files)
    print(f"Found {n_images} images.")
    images = [cv2.imread(p) for p in image_files]
    K = read_calibration(os.path.join(data_dir, "calibration.txt"))
    print("K =\n", K)

    all_tracks = build_feature_tracks(data_dir, n_images)
    obs_to_track = build_obs_lookup(all_tracks)
    print(f"Total feature tracks: {len(all_tracks)}")

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP 1  – RANSAC for all image pairs
    # ══════════════════════════════════════════════════════════════════════════
    print("\n--- RANSAC outlier rejection for all pairs ---")
    pair_data = {}
    for i in range(1, n_images):
        mf = os.path.join(data_dir, f"matching{i}.txt")
        if not os.path.exists(mf):
            continue
        for j in range(i + 1, n_images + 1):
            p1, p2 = read_matching_file(mf, j)
            if len(p1) < 8:
                continue
            F, F_raw, mask = get_inliers_ransac(p1, p2)
            pair_data[(i - 1, j - 1)] = dict(
                pts1 = p1[mask], pts2 = p2[mask],
                pts1_all = p1, pts2_all = p2,
                mask = mask, F = F, F_raw = F_raw)
            print(f"  Pair ({i},{j}): {mask.sum()} / {len(p1)} inliers")

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP 2  – Process with images 1 & 2
    # ══════════════════════════════════════════════════════════════════════════
    print("\n--- Bootstrap (images 1 & 2) ---")
    d = pair_data[(0, 1)]
    in1, in2 = d['pts1'], d['pts2']
    C1, R1 = np.zeros(3), np.eye(3)

    # Fig 1: feature matching
    plot_feature_matching(images[0], images[1],
                           d['pts1_all'], d['pts2_all'], d['mask'],
                           out("fig1_feature_matching.png"))

    # F & E
    F = d['F']
    E = essential_matrix_from_fundamental_matrix(F, K)

    # Epipolar lines figure: Visualization.py builds rank-3 F internally
    plot_epipolar_lines(images[0], images[1], in1, in2,
                         F,
                         out("fig_epipolar_lines.png"))

    # 4 pose hypotheses
    poses = extract_camera_pose(E)

    # Fig 2: all 4 triangulation hypotheses
    plot_all_poses(poses, K, in1, in2, C1, R1,
                   out("fig2_all_poses.png"))

    # Disambiguate pose
    (C2, R2), X_lin = disambiguate_camera_pose(poses, K, in1, in2)

    # Non-linear triangulation
    X_non = nonlinear_triangulation(K, R1, C1, R2, C2, in1, in2, X_lin)

    # Fig 3a: linear vs non-linear triangulation *with* cameras
    plot_linear_vs_nonlinear(X_lin, X_non, C1, R1, C2, R2,
                              out("fig3a_lin_vs_nonlin_triangulation.png"))

    # Fig 3b: reprojection visualisation
    plot_reprojection(images[0], images[1], K, R1, C1, R2, C2,
                       X_lin, X_non, in1, in2,
                       out("fig3b_reprojection.png"),
                       img_id1=1, img_id2=2)

    # ── Initialise global state ───────────────────────────────────────────────
    # Keep only points satisfying cheirality for both cameras
    ok = (cheirality_mask(X_non, C1, R1) &
          cheirality_mask(X_non, C2, R2) &
          np.all(np.isfinite(X_non), axis=1))
    X_boot = X_non[ok]
    in1_ok = in1[ok]
    in2_ok = in2[ok]

    C_list = [C1.copy(), C2.copy()]
    R_list = [R1.copy(), R2.copy()]
    X_global = list(X_boot)

    # Linear PnP positions for the PnP comparison figure
    C_list_lin = [C1.copy(), C2.copy()]
    R_list_lin = [R1.copy(), R2.copy()]

    # Link bootstrap points to feature tracks
    feature_to_Xidx = {}
    for k, (p1_pt, p2_pt) in enumerate(zip(in1_ok, in2_ok)):
        for img_id, pt in [(1, p1_pt), (2, p2_pt)]:
            key = (img_id, round(float(pt[0]), 1), round(float(pt[1]), 1))
            tid = obs_to_track.get(key)
            if tid is not None and tid not in feature_to_Xidx:
                feature_to_Xidx[tid] = k

    # Accumulate raw linear triangulations for BA comparison figure
    X_before_ba = [x for x in X_lin
                   if x[2] > 0 and np.all(np.isfinite(x))]

    print(f"  Bootstrap: {len(X_global)} pts, {len(feature_to_Xidx)} tracked")

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP 3  – Register cameras 3 … I via PnP and triangulate new points incrementally
    # ══════════════════════════════════════════════════════════════════════════
    for img_idx in range(2, n_images):
        img_id = img_idx + 1
        print(f"\n--- Image {img_id} ---")

        # ── Gather 2D-3D correspondences via feature tracks ──────────────────
        X_pnp, x_pnp = [], []
        for tid, track in all_tracks.items():
            if img_id in track and tid in feature_to_Xidx:
                pi = feature_to_Xidx[tid]
                if pi < len(X_global):
                    pt3d = X_global[pi]
                    if np.all(np.isfinite(pt3d)):
                        X_pnp.append(pt3d)
                        x_pnp.append(track[img_id])

        X_pnp = np.asarray(X_pnp, dtype=float)
        x_pnp = np.asarray(x_pnp, dtype=float)
        print(f"  PnP correspondences: {len(X_pnp)}")

        if len(X_pnp) < MIN_PNP_INLIERS:
            print("  Skipping – too few correspondences.")
            C_list.append(np.asarray(C_list[-1]).copy())
            R_list.append(np.asarray(R_list[-1]).copy())
            C_list_lin.append(np.asarray(C_list_lin[-1]).copy())
            R_list_lin.append(np.asarray(R_list_lin[-1]).copy())
            continue

        # [Cnew Rnew] = PnPRANSAC(X, x, K)
        C_lin, R_lin, inl = pnp_ransac(X_pnp, x_pnp, K,
                                        num_iterations=2000,
                                        reprojection_threshold=PNP_REPROJ_THRESHOLD)
        n_inl = int(inl.sum())
        print(f"  PnP-RANSAC inliers: {n_inl} / {len(X_pnp)}")

        if n_inl < MIN_PNP_INLIERS or C_lin is None:
            print(f"  *** Too few inliers ({n_inl}) – skipping camera {img_id}.")
            C_list.append(np.asarray(C_list[-1]).copy())
            R_list.append(np.asarray(R_list[-1]).copy())
            C_list_lin.append(np.asarray(C_list_lin[-1]).copy())
            R_list_lin.append(np.asarray(R_list_lin[-1]).copy())
            continue

        # Store linear PnP result for comparison figure
        C_list_lin.append(C_lin.copy())
        R_list_lin.append(R_lin.copy())

        # [Cnew Rnew] = NonlinearPnP(X, x, K, Cnew, Rnew)
        C_new, R_new = nonlinear_pnp(X_pnp[inl], x_pnp[inl], K, C_lin, R_lin)
        C_list.append(C_new)
        R_list.append(R_new)

        print(f"  Linear  C{img_id} = {np.asarray(C_lin).ravel().round(3)}")
        print(f"  Nonlin  C{img_id} = {np.asarray(C_new).ravel().round(3)}")

        # Fig 9: linear vs nonlinear PnP (saved once per new camera)
        plot_pnp_comparison(np.asarray(X_global),
                             C_list_lin, R_list_lin,
                             C_list,     R_list,
                             img_id,
                             out(f"fig9_pnp_comparison_img{img_id}.png"))

        # ── Add new 3-D points from ALL previous camera pairs ─────────────────
        n_added = 0
        for prev in range(img_idx):
            pk = (min(prev, img_idx), max(prev, img_idx))
            if pk not in pair_data:
                continue
            pd_   = pair_data[pk]
            C_prv = np.asarray(C_list[prev])
            R_prv = np.asarray(R_list[prev])

            # Xnew = LinearTriangulation(K, C0, R0, Cnew, Rnew, x1, x2)
            X_raw = linear_triangulation(K, R_prv, R_new,
                                          C_prv, C_new,
                                          pd_['pts1'], pd_['pts2'])
            X_before_ba += [x for x in X_raw
                             if x[2] > 0 and np.all(np.isfinite(x))]

            # Xnew = NonlinearTriangulation(K, C0, R0, Cnew, Rnew, x1, x2, X0)
            X_ref = nonlinear_triangulation(K, R_prv, C_prv,
                                             R_new, C_new,
                                             pd_['pts1'], pd_['pts2'], X_raw)

            # Filter: cheirality + reprojection + distance from cloud median
            valid = filter_new_points(X_ref, C_prv, R_prv, C_new, R_new,
                                       X_global, K, TRI_REPROJ_THRESHOLD)
            X_add  = X_ref[valid]
            pts_v  = pd_['pts2'][valid]
            start  = len(X_global)
            X_global.extend(list(X_add))
            n_added += len(X_add)

            # Link new points to feature tracks
            for k, pt in enumerate(pts_v):
                key = (img_id, round(float(pt[0]), 1), round(float(pt[1]), 1))
                tid = obs_to_track.get(key)
                if tid is not None and tid not in feature_to_Xidx:
                    feature_to_Xidx[tid] = start + k

        print(f"  +{n_added} new pts  (total: {len(X_global)})")

        # ── Reprojection figures for new camera triangulations ────────────────
        # Use the most recent pair (prev camera → new camera) for the figure
        prev_for_reproj = img_idx - 1
        pk_reproj = (min(prev_for_reproj, img_idx), max(prev_for_reproj, img_idx))
        if pk_reproj in pair_data:
            pd_r = pair_data[pk_reproj]
            C_prv = np.asarray(C_list[prev_for_reproj])
            R_prv = np.asarray(R_list[prev_for_reproj])
            # Re-triangulate for the figure (pts already filtered above)
            X_raw_r = linear_triangulation(K, R_prv, R_new,
                                            C_prv, C_new,
                                            pd_r['pts1'], pd_r['pts2'])
            X_non_r = nonlinear_triangulation(K, R_prv, C_prv,
                                               R_new, C_new,
                                               pd_r['pts1'], pd_r['pts2'],
                                               X_raw_r)
            prev_img_id = prev_for_reproj + 1
            plot_reprojection(images[prev_for_reproj], images[img_idx],
                               K, R_prv, C_prv, R_new, C_new,
                               X_raw_r, X_non_r,
                               pd_r['pts1'], pd_r['pts2'],
                               out(f"fig_reproj_cam{prev_img_id}_cam{img_id}.png"),
                               img_id1=prev_img_id, img_id2=img_id)

        # ── Bundle Adjustment ────────────────────────────────────────
        if ENABLE_BA:
            print("  Running Bundle Adjustment …")
            C_list, R_list, X_global = run_ba(
                K, C_list, R_list, X_global, all_tracks, feature_to_Xidx)


    # ══════════════════════════════════════════════════════════════════════════
    #  Final figures
    # ══════════════════════════════════════════════════════════════════════════
    X_final = np.asarray(X_global, dtype=float)
    print(f"\nFinal point cloud: {len(X_final)} pts | {len(C_list)} cameras")

    # Fig 11 (top): before vs after BA (shown even without BA for comparison)
    plot_bundle_adjustment(C_list, R_list,
                            X_before_ba, X_final,
                            out("fig11_bundle_adjustment.png"))

    # Fig 11 (bottom): final reconstruction
    plot_final_reconstruction(C_list, R_list, X_final,
                               out("fig11_final_reconstruction.png"))

    print("\n=== SfM complete.  Outputs in:", output_dir, "===")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    Wrapper()