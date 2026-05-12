"""
NonlinearPnP.py
===============
Refine camera pose by minimising reprojection error with nonlinear optimisation.
Rotation is parameterised as a unit quaternion q, and the initial guess (C0, R0) comes from LinearPnP.
Solved with scipy.optimize.least_squares, using the Levenberg-Marquardt.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot


# ─────────────────────────────────────────────────────────────────────────────
def nonlinear_pnp(X_world: np.ndarray,
                  x_img:   np.ndarray,
                  K:       np.ndarray,
                  C_init,
                  R_init:  np.ndarray):
    """
    Refine camera pose by minimising total reprojection error.

    Parameters
    ----------
    X_world : (N, 3)   3-D world points
    x_img   : (N, 2)   pixel observations
    K       : (3, 3)   intrinsic matrix
    C_init  : (3,) or (3,1)   initial camera centre from LinearPnP
    R_init  : (3, 3)           initial rotation from LinearPnP

    Returns
    -------
    C_ref : (3,)     refined camera centre
    R_ref : (3, 3)   refined rotation matrix
    """
    X_world = np.asarray(X_world, dtype=float)
    x_img = np.asarray(x_img,   dtype=float)
    K = np.asarray(K,       dtype=float)
    C0 = np.asarray(C_init,  dtype=float).ravel()
    R0 = np.asarray(R_init,  dtype=float)

    def _residuals(params: np.ndarray) -> np.ndarray:
        """Return flat (2N,) reprojection residuals."""
        C = params[:3].reshape(3, 1)
        R = Rot.from_quat(params[3:7]).as_matrix()

        P   = K @ R @ np.hstack((np.eye(3), -C))
        X_h = np.column_stack((X_world, np.ones(len(X_world))))
        x_p = (P @ X_h.T).T
        x_p = x_p[:, :2] / x_p[:, 2:3]        # projected (N, 2)

        return (x_img - x_p).ravel()            # (2N,)

    q0 = Rot.from_matrix(R0).as_quat()
    params = np.hstack((C0, q0))

    result = least_squares(_residuals, params, method='lm')

    C_ref = result.x[:3]
    R_ref = Rot.from_quat(result.x[3:7]).as_matrix()

    return C_ref, R_ref