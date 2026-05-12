"""
ExtractCameraPose.py
====================
Decompose the Essential Matrix into four (C, R) pose hypotheses.

Given  E = U D V^T  and  W = [0 -1 0;  1 0 0;  0 0 1]:

    C1 =  U[:,2]   R1 = U   W   V^T
    C2 = -U[:,2]   R2 = U   W   V^T
    C3 =  U[:,2]   R3 = U  W^T  V^T
    C4 = -U[:,2]   R4 = U  W^T  V^T

det(R) must equal +1.  If det(R) = -1 the pose is corrected:
    C ← -C,   R ← -R
"""

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
def extract_camera_pose(E: np.ndarray):
    """
    Decompose the Essential Matrix into 4 (C, R) pose hypotheses.

    Parameters
    ----------
    E : (3, 3)   essential matrix

    Returns
    -------
    poses : list of 4 tuples  (C, R)
                C : (3,) camera centre in world coordinates
                R : (3, 3) rotation matrix with det = +1
    """
    E = np.asarray(E, dtype=float)
    U, _, Vt = np.linalg.svd(E)

    # W matrix
    W = np.array([[0., -1., 0.],
                  [1.,  0., 0.],
                  [0.,  0., 1.]])

    t = U[:, 2]   # translation direction (last column of U)

    # Four hypotheses: {UWVt, UW^TVt} × {+t, -t}
    candidates = [
        (t,  U @ W   @ Vt),
        (-t, U @ W   @ Vt),
        (t,  U @ W.T @ Vt),
        (-t, U @ W.T @ Vt),
    ]

    poses = []
    for C, R in candidates:
        # Enforce det(R) = +1
        if np.linalg.det(R) < 0:
            R = -R
            C = -C
        poses.append((C.copy(), R.copy()))

    return poses