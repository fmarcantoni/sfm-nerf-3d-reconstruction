"""
EssentialMatrixFromFundamentalMatrix.py
=======================================
Compute the Essential Matrix from F and K using the formula:

    E = K^T  F  K

The singular values of the result are corrected to (1, 1, 0) because
noise in K can cause them to deviate:

    E = U  diag(1, 1, 0)  V^T
"""

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
def essential_matrix_from_fundamental_matrix(F: np.ndarray,
                                              K: np.ndarray) -> np.ndarray:
    """
    Compute the Essential Matrix from F and the intrinsic matrix K.

    Parameters
    ----------
    F : (3, 3)   fundamental matrix
    K : (3, 3)   camera intrinsic matrix

    Returns
    -------
    E : (3, 3)   essential matrix with singular values exactly (1, 1, 0)
    """
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)

    # E = K^T F K
    E = K.T @ F @ K

    # Correct singular values to (1, 1, 0)
    U, _, Vt = np.linalg.svd(E)
    E = U @ np.diag([1.0, 1.0, 0.0]) @ Vt

    return E