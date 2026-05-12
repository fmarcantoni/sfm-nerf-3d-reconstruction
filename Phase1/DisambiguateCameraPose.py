"""
DisambiguateCameraPose.py
=========================
Select the unique correct pose from the four hypotheses by checking the
cheirality condition:

    A 3-D point X is in front of camera i if:  r3_i · (X - C_i) > 0

where r3_i is the third row of R_i (optical z-axis).

Camera 1 is fixed at  C1 = 0,  R1 = I.
The best configuration is the one that maximises the number of points
satisfying cheirality for both cameras simultaneously.
"""

import numpy as np
from LinearTriangulation import linear_triangulation


# ─────────────────────────────────────────────────────────────────────────────
def disambiguate_camera_pose(poses, K: np.ndarray,
                              pts1: np.ndarray,
                              pts2: np.ndarray):
    """
    Find the unique correct camera pose via the cheirality condition.

    Parameters
    ----------
    poses : list of 4 (C, R) tuples   from ExtractCameraPose
    K     : (3, 3)   intrinsic matrix
    pts1  : (N, 2)   inlier 2-D points in image 1
    pts2  : (N, 2)   inlier 2-D points in image 2

    Returns
    -------
    best_pose : (C, R) tuple   the disambiguated camera pose for image 2
    best_X    : (N, 3)         triangulated 3-D points for the best pose
    """
    # Camera 1 is at the origin
    C1 = np.zeros(3)
    R1 = np.eye(3)

    best_count = -1
    best_pose = None
    best_X = None

    for C2, R2 in poses:
        C2 = np.asarray(C2, dtype=float)
        R2 = np.asarray(R2, dtype=float)

        X = linear_triangulation(K, R1, R2, C1, C2, pts1, pts2)

        # Cheirality: point must be in front of both cameras
        # Camera 1 (R=I, C=0): z-coordinate > 0
        front_cam1 = X[:, 2] > 0
        # Camera 2: R2[2,:] · (X - C2) > 0
        front_cam2 = (R2[2, :] @ (X - C2).T) > 0

        count = int((front_cam1 & front_cam2).sum())

        if count > best_count:
            best_count = count
            best_pose  = (C2.copy(), R2.copy())
            best_X     = X.copy()

    return best_pose, best_X