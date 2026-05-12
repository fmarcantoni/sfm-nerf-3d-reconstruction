"""
GetInlierRANSAC.py
==================
RANSAC-based outlier rejection for feature correspondences using the
Fundamental Matrix epipolar constraint.

After RANSAC the best F is re-estimated from all inliers for maximum
accuracy.  A second 'raw' full-rank F is also produced for epipolar
line visualisation to show rank-3 vs rank-2 comparison.
"""

import numpy as np
from EstimateFundamentalMatrix import estimate_fundamental_matrix, normalize_points


# ─────────────────────────────────────────────────────────────────────────────
def get_inliers_ransac(pts1: np.ndarray,
                        pts2: np.ndarray,
                        num_iterations: int = 2000,
                        threshold: float = 0.05):
    """
    Estimate F and find inlier correspondences via RANSAC.

    Inlier criterion:  |x2j^T F x1j| < epsilon

    Parameters
    ----------
    pts1           : (N, 2)   pixel coordinates in image 1
    pts2           : (N, 2)   pixel coordinates in image 2
    num_iterations : int      number of RANSAC iterations
    threshold      : float    epsilon  –  epipolar error threshold

    Returns
    -------
    best_F       : (3, 3)  rank-2 fundamental matrix re-estimated from inliers
    best_F_raw   : (3, 3)  full-rank F (before rank-2 enforcement) for viz
    best_inliers : (N,)    bool mask – True for inliers
    """
    pts1 = np.asarray(pts1, dtype=float)
    pts2 = np.asarray(pts2, dtype=float)
    N = len(pts1)
    assert N >= 8, "Need at least 8 correspondences for RANSAC."

    # Homogeneous coordinates for fast epipolar error evaluation
    pts1_h = np.column_stack((pts1, np.ones(N)))
    pts2_h = np.column_stack((pts2, np.ones(N)))

    n = 0
    best_F = None
    best_inliers = np.zeros(N, dtype=bool)
    rng = np.random.default_rng(42)      # reproducible

    for _ in range(num_iterations):

        # choose 8 random correspondences
        idx = rng.choice(N, 8, replace=False)
        try:
            F = estimate_fundamental_matrix(pts1[idx], pts2[idx])
        except Exception:
            continue

        # Epipolar error: |x2^T F x1| for every correspondence
        error = np.abs(np.einsum('ij,ij->i', pts2_h, (F @ pts1_h.T).T))
        inliers = error < threshold
        count = int(inliers.sum())

        if count > n:
            n = count
            best_inliers = inliers
            best_F = F

    # ── Re-estimate from all inliers for a more accurate F ───────────────
    if n >= 8:
        try:
            best_F = estimate_fundamental_matrix(pts1[best_inliers],
                                                  pts2[best_inliers])
        except Exception:
            pass
        # Refresh inlier mask with the refined F
        error = np.abs(np.einsum('ij,ij->i', pts2_h, (best_F @ pts1_h.T).T))
        best_inliers = error < threshold

    # ── Build F_raw: DLT solution WITHOUT the rank-2 SVD fix ─────────────
    # Used to demonstrate the visual difference between rank-3 and rank-2 F.
    best_F_raw = _compute_f_raw(pts1[best_inliers], pts2[best_inliers], best_F)

    return best_F, best_F_raw, best_inliers


# ─────────────────────────────────────────────────────────────────────────────
def _compute_f_raw(pts1: np.ndarray,
                   pts2: np.ndarray,
                   fallback: np.ndarray) -> np.ndarray:
    """
    Compute the normalised DLT solution for F without zeroing the
    smallest singular value, giving a raw full-rank matrix.

    Parameters
    ----------
    pts1, pts2 : inlier point sets  (N, 2)
    fallback   : returned if computation fails

    Returns
    -------
    F_raw : (3, 3)   full-rank F (canonical scale)
    """
    if len(pts1) < 8:
        return fallback.copy() if fallback is not None else np.eye(3)

    try:
        pts1_n, T1 = normalize_points(pts1)
        pts2_n, T2 = normalize_points(pts2)
        u1, v1 = pts1_n[:, 0], pts1_n[:, 1]
        u2, v2 = pts2_n[:, 0], pts2_n[:, 1]
        ones = np.ones(len(pts1))

        A = np.column_stack([u2*u1, u2*v1, u2,
                              v2*u1, v2*v1, v2,
                              u1,    v1,    ones])
        _, _, Vt = np.linalg.svd(A)
        F_raw = Vt[-1].reshape(3, 3)       # NO rank-2 fix
        F_raw = T2.T @ F_raw @ T1
        if abs(F_raw[2, 2]) > 1e-10:
            F_raw = F_raw / F_raw[2, 2]
        return F_raw
    except Exception:
        return fallback.copy() if fallback is not None else np.eye(3)