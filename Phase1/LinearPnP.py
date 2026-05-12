"""
LinearPnP.py
============
Perspective-n-Point pose estimation.

LinearPnP
---------
Estimate camera pose (C, R) from ≥6 3D-2D correspondences via DLT.

  1. Normalise image points: x_n = K^{-1} x.
  2. Build 2N×12 linear system A from the projection constraint.
  3. Solve Af = 0 via SVD; reshape last row of V^T into 3×4 matrix P.
  4. Recover M = P[:, :3] and decompose M = U D V^T  →  R = U V^T.
  5. Correct sign: if det(R) < 0, flip R and p4.
  6. Recover scale s = median(D) and  C = -R^T (p4/s).

PnPRANSAC
---------
Robust PnP via RANSAC. Inlier criterion (squared reprojection):
    e = (u - x_p[0])² + (v - x_p[1])²  <  epsilon_r²
"""

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
def linear_pnp(X_world: np.ndarray,
               x_img:   np.ndarray,
               K:       np.ndarray):
    """
    Estimate camera pose (C, R) from 3D-2D correspondences via DLT.

    Parameters
    ----------
    X_world : (N, 3)   3-D world points  (N >= 6)
    x_img   : (N, 2)   pixel observations
    K       : (3, 3)   intrinsic matrix

    Returns
    -------
    C : (3,)     camera centre in world coordinates
    R : (3, 3)   rotation matrix with det = +1
    """
    N = len(X_world)
    assert N >= 6, "LinearPnP requires at least 6 correspondences."

    # Normalise image points  x_n = K^{-1} x
    K_inv = np.linalg.inv(K)
    x_h = np.column_stack((x_img, np.ones(N)))
    x_n = (K_inv @ x_h.T).T          # (N, 3)  normalised homogeneous

    # Build 2N×12 design matrix
    A = np.zeros((2 * N, 12))
    for i in range(N):
        X = np.append(X_world[i], 1.0)   # homogeneous 3-D
        u = x_n[i, 0]
        v = x_n[i, 1]
        A[2*i, :4] = X
        A[2*i, 8:12] = -u * X
        A[2*i+1, 4:8] = X
        A[2*i+1, 8:12] = -v * X

    _, _, Vt = np.linalg.svd(A)
    P = Vt[-1].reshape(3, 4)

    M, p4 = P[:, :3], P[:, 3]

    # Recover R via SVD of M
    U, S, Vt_r = np.linalg.svd(M)
    R = U @ Vt_r

    # Enforce det(R) = +1
    if np.linalg.det(R) < 0:
        R = -R
        p4 = -p4

    # Scale: median of singular values of M
    s = np.median(S)
    if abs(s) < 1e-10:
        s = 1.0

    # Try both signs, pick the one where more points are in front of the camera
    for sign in [1.0, -1.0]:
        t_try = sign * p4 / s
        C_try = -R.T @ t_try
        # Cheirality: r3 · (X - C) > 0 for inlier points
        depth = np.asarray(R)[2] @ (X_world - C_try).T
        if (depth > 0).sum() >= N / 2:
            return C_try, R

    # Fallback if neither sign wins clearly
    t = p4 / s
    C = -R.T @ t
    return C, R


# ─────────────────────────────────────────────────────────────────────────────
def reprojection_error_sq(X_world: np.ndarray,
                            x_img:   np.ndarray,
                            C:       np.ndarray,
                            R:       np.ndarray,
                            K:       np.ndarray) -> np.ndarray:
    """
    Squared Euclidean reprojection error for N correspondences.

    Returns (N,) array of  (u - u')² + (v - v')²  values.
    """
    P   = K @ R @ np.hstack((np.eye(3), -np.asarray(C).reshape(3, 1)))
    X_h = np.column_stack((X_world, np.ones(len(X_world))))
    x_p = (P @ X_h.T).T
    x_p = x_p[:, :2] / x_p[:, 2:3]
    return np.sum((x_img - x_p) ** 2, axis=1)


# ─────────────────────────────────────────────────────────────────────────────
def pnp_ransac(X_world: np.ndarray,
               x_img:   np.ndarray,
               K:       np.ndarray,
               num_iterations: int   = 2000,
               reprojection_threshold: float = 8.0):
    """
    Robust PnP via RANSAC.

    Inlier criterion:
        (u - u')² + (v - v')²  <  epsilon_r²

    Parameters
    ----------
    X_world                : (N, 3)
    x_img                  : (N, 2)
    K                      : (3, 3)
    num_iterations         : int     RANSAC iterations M
    reprojection_threshold : float   epsilon_r  (pixels)

    Returns
    -------
    C_best    : (3,)
    R_best    : (3, 3)
    best_mask : (N,) bool   inlier mask for best model
    """
    N = len(X_world)
    epsilon_r = reprojection_threshold ** 2
    n = 0
    best_mask = np.zeros(N, dtype=bool)
    C_best = None
    R_best = None
    rng = np.random.default_rng()      # no fixed seed – called per camera

    for _ in range(num_iterations):
        idx = rng.choice(N, 6, replace=False)
        try:
            C, R = linear_pnp(X_world[idx], x_img[idx], K)
        except Exception:
            continue

        e = reprojection_error_sq(X_world, x_img, C, R, K)
        mask = e < epsilon_r
        count = int(mask.sum())
        if count > n:
            n, best_mask, C_best, R_best = count, mask, C, R

    # Re-estimate from all inliers
    if n >= 6 and C_best is not None:
        try:
            C_best, R_best = linear_pnp(X_world[best_mask], x_img[best_mask], K)
            e = reprojection_error_sq(X_world, x_img, C_best, R_best, K)
            best_mask = e < epsilon_r
        except Exception:
            pass

    return C_best, R_best, best_mask