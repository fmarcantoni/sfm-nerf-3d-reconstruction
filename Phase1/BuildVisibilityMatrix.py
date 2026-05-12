"""
BuildVisibilityMatrix.py
========================
Construct the I×J binary visibility matrix V where V[i, j] = 1 if the
j-th 3-D point is visible from the i-th camera.
"""

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
def build_visibility_matrix(num_cameras:    int,
                             num_points:     int,
                             camera_indices: np.ndarray,
                             point_indices:  np.ndarray) -> np.ndarray:
    """
    Build the I×J binary visibility matrix.

    Parameters
    ----------
    num_cameras    : int    total number of cameras  I
    num_points     : int    total number of 3-D points  J
    camera_indices : (M,)   0-based camera index per observation
    point_indices  : (M,)   0-based point  index per observation

    Returns
    -------
    V : (I, J)  int array  –  V[i, j] = 1 if camera i sees point j
    """
    V = np.zeros((num_cameras, num_points), dtype=np.int32)
    V[camera_indices, point_indices] = 1
    return V