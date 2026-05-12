"""
EstimateFundamentalMatrix.py
============================
Normalised 8-point algorithm to compute the Fundamental Matrix F such that:

    x2^T F x1 = 0

Pipeline
--------
1. Normalization: translate centroid to origin, scale so the average
   Euclidean distance from the origin equals sqrt(2).
2. Build the (N×9) design matrix A from the epipolar constraint.
3. Solve Af = 0 via SVD, where the solution is the last row of V^T.
4. Enforce rank-2: zero the smallest singular value of F.
5. Denormalise: F = T2^T * F_norm * T1.
6. Scale so F[2,2] = 1 for a canonical form.
"""

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
def normalize_points(pts: np.ndarray):
    """
    Normalise 2-D pixel coordinates for numerical stability.

    Translation brings the centroid to the origin; isotropic scaling sets
    the mean distance from the origin to sqrt(2).

    Parameters
    ----------
    pts : (N, 2) array   pixel coordinates

    Returns
    -------
    pts_norm : (N, 3)   normalised homogeneous coordinates
    T        : (3, 3)   normalisation transform  (pts_norm = T @ pts_homog)
    """
    pts = np.asarray(pts, dtype=float)[:, :2]
    mean = pts.mean(axis=0)
    shift = pts - mean
    d_mean = np.mean(np.linalg.norm(shift, axis=1))
    scale = np.sqrt(2.0) / max(d_mean, 1e-8)      # check against degenerate

    T = np.array([[scale,  0,     -scale * mean[0]],
                  [0,      scale, -scale * mean[1]],
                  [0,      0,      1.0]])

    # Convert to homogeneous and apply T
    pts_h = np.column_stack((pts, np.ones(len(pts))))
    pts_norm = (T @ pts_h.T).T
    return pts_norm, T


# ─────────────────────────────────────────────────────────────────────────────
def estimate_fundamental_matrix(pts1: np.ndarray,
                                 pts2: np.ndarray) -> np.ndarray:
    """
    Estimate the Fundamental Matrix via the normalised 8-point algorithm.

    Satisfies   x2^T F x1 = 0   for all corresponding pairs.

    Parameters
    ----------
    pts1 : (N, 2)   pixel coordinates in image 1   (N >= 8)
    pts2 : (N, 2)   pixel coordinates in image 2

    Returns
    -------
    F : (3, 3)   rank-2 fundamental matrix, scaled so F[2,2] = 1
    """
    pts1 = np.asarray(pts1, dtype=float)
    pts2 = np.asarray(pts2, dtype=float)
    assert len(pts1) >= 8, "Need at least 8 point correspondences."
    assert len(pts1) == len(pts2), "pts1 and pts2 must have the same length."

    # ── Step 1: Normalise ─────────────────────────────────────────────────
    pts1_n, T1 = normalize_points(pts1)
    pts2_n, T2 = normalize_points(pts2)

    u1, v1 = pts1_n[:, 0], pts1_n[:, 1]
    u2, v2 = pts2_n[:, 0], pts2_n[:, 1]
    ones = np.ones(len(pts1))

    # ── Step 2: Design matrix A  (N×9) ───────────────────────────────────
    # Each row encodes one epipolar constraint:
    #   [u2*u1, u2*v1, u2, v2*u1, v2*v1, v2, u1, v1, 1]
    A = np.column_stack([
        u2*u1, u2*v1, u2,
        v2*u1, v2*v1, v2,
        u1,    v1,    ones
    ])

    # ── Step 3: Solve Af = 0  →  last row of V^T ─────────────────────────
    _, _, Vt = np.linalg.svd(A)
    F = Vt[-1].reshape(3, 3)

    # ── Step 4: Enforce rank-2 by zeroing the smallest singular value ─────
    U, S, Vt2 = np.linalg.svd(F)
    S[2] = 0.0
    F = U @ np.diag(S) @ Vt2

    # ── Step 5: Denormalise  F = T2^T * F_norm * T1 ───────────────────────
    F = T2.T @ F @ T1

    # ── Step 6: Canonical scale so F[2,2] = 1 ────────────────────────────
    if abs(F[2, 2]) > 1e-10:
        F = F / F[2, 2]

    return F