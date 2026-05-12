"""
NonlinearTriangulation.py
=========================
Refine linearly triangulated 3-D points by minimising the geometric
reprojection error in both views, solved with scipy.optimize.least_squares (Levenberg-Marquardt method), with
the initial guess X0 coming from linear triangulation.
"""

import numpy as np
from scipy.optimize import least_squares


# ─────────────────────────────────────────────────────────────────────────────
def nonlinear_triangulation(K: np.ndarray,
                             R1: np.ndarray, C1: np.ndarray,
                             R2: np.ndarray, C2: np.ndarray,
                             pts1: np.ndarray,
                             pts2: np.ndarray,
                             X_init: np.ndarray) -> np.ndarray:
    """
    Refine 3-D points to minimise reprojection error in two views.

    Parameters
    ----------
    K : (3, 3) intrinsic matrix
    R1, C1 : pose of camera 1  (R: 3×3, C: 3-vector)
    R2, C2 : pose of camera 2  (R: 3×3, C: 3-vector)
    pts1 : (N, 2)   observed 2-D points in image 1
    pts2 : (N, 2)   observed 2-D points in image 2
    X_init : initial 3-D points from linear triangulation

    Returns
    -------
    X_refined : (N, 3)   refined 3-D points
    """
    K  = np.asarray(K,  dtype=float)
    R1 = np.asarray(R1, dtype=float)
    R2 = np.asarray(R2, dtype=float)
    C1 = np.asarray(C1, dtype=float).ravel()
    C2 = np.asarray(C2, dtype=float).ravel()

    I  = np.eye(3)
    P1 = K @ R1 @ np.hstack((I, -C1.reshape(3, 1)))
    P2 = K @ R2 @ np.hstack((I, -C2.reshape(3, 1)))

    # Accept homogeneous (N, 4) input
    X_init = np.asarray(X_init, dtype=float)
    if X_init.ndim == 2 and X_init.shape[1] == 4:
        X0 = X_init[:, :3] / X_init[:, 3:4]
    else:
        X0 = X_init.copy()

    def _residuals(X_flat, pt1, pt2):
        """4-vector residual: [du1, dv1, du2, dv2]."""
        X_h = np.append(X_flat, 1.0)
        p1  = P1 @ X_h;  p1 = p1[:2] / p1[2]
        p2  = P2 @ X_h;  p2 = p2[:2] / p2[2]
        return np.array([pt1[0] - p1[0],
                         pt1[1] - p1[1],
                         pt2[0] - p2[0],
                         pt2[1] - p2[1]])

    N = len(X0)
    X_refined  = np.empty((N, 3))
    for i in range(N):
        res = least_squares(_residuals, X0[i], 
                            args=(pts1[i], pts2[i]),
                            method='lm')
        X_refined[i] = res.x

    return X_refined