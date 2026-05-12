"""
LinearTriangulation.py
======================
Triangulate 3-D points from two camera poses using the DLT.

Projection matrix:   P = K R [I | -C]

For each correspondence (u1, v1) ↔ (u2, v2), the 4×4 linear system A
is formed from:

    u1 * P1[2,:] - P1[0,:]
    v1 * P1[2,:] - P1[1,:]
    u2 * P2[2,:] - P2[0,:]
    v2 * P2[2,:] - P2[1,:]

The solution is the last row of V^T from SVD(A), converted to
inhomogeneous 3-D coordinates.
"""

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
def linear_triangulation(K: np.ndarray,
                          R1: np.ndarray, R2: np.ndarray,
                          C1: np.ndarray, C2: np.ndarray,
                          pts1: np.ndarray,
                          pts2: np.ndarray) -> np.ndarray:
    """
    Triangulate 3-D points from two camera poses using DLT.

    Parameters
    ----------
    K    : (3, 3)   intrinsic matrix (shared by both cameras)
    R1   : (3, 3)   rotation – camera 1
    R2   : (3, 3)   rotation – camera 2
    C1   : (3,)     centre – camera 1  (world coordinates)
    C2   : (3,)     centre – camera 2  (world coordinates)
    pts1 : (N, 2)   2-D observations in image 1
    pts2 : (N, 2)   2-D observations in image 2

    Returns
    -------
    X : (N, 3)   triangulated 3-D points (inhomogeneous)
    """
    K  = np.asarray(K,  dtype=float)
    R1 = np.asarray(R1, dtype=float)
    R2 = np.asarray(R2, dtype=float)
    C1 = np.asarray(C1, dtype=float).ravel()
    C2 = np.asarray(C2, dtype=float).ravel()

    I = np.eye(3)
    P1 = K @ R1 @ np.hstack((I, -C1.reshape(3, 1)))   # (3, 4)
    P2 = K @ R2 @ np.hstack((I, -C2.reshape(3, 1)))   # (3, 4)

    N = len(pts1)
    X = np.empty((N, 3))

    for i in range(N):
        u1, v1 = float(pts1[i, 0]), float(pts1[i, 1])
        u2, v2 = float(pts2[i, 0]), float(pts2[i, 1])

        A = np.array([
            u1 * P1[2, :] - P1[0, :],
            v1 * P1[2, :] - P1[1, :],
            u2 * P2[2, :] - P2[0, :],
            v2 * P2[2, :] - P2[1, :],
        ])

        _, _, Vt = np.linalg.svd(A)
        X_h = Vt[-1]                         # last row of V^T
        X[i] = X_h[:3] / X_h[3]              # dehomogenise

    return X