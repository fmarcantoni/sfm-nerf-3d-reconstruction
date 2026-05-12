"""
BundleAdjustment.py
===================
Sparse Bundle Adjustment for jointly refining camera poses and 3-D points.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as Rot


# ─────────────────────────────────────────────────────────────────────────────
#  Parameter packing / unpacking
# ─────────────────────────────────────────────────────────────────────────────

def _pack(camera_params: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.concatenate([camera_params.ravel(), X.ravel()])


def _unpack(params: np.ndarray, n_cams: int, n_pts: int):
    cam_params = params[:n_cams * 7].reshape(n_cams, 7)
    X = params[n_cams * 7:].reshape(n_pts, 3)
    return cam_params, X


# ─────────────────────────────────────────────────────────────────────────────
#  Residual function for least-squares optimization
# ─────────────────────────────────────────────────────────────────────────────

def _residuals(params, n_cams, n_pts, K,
               camera_indices, point_indices, observations):
    cam_params, X = _unpack(params, n_cams, n_pts)
    M = len(observations)
    res = np.empty(2 * M)
    for k in range(M):
        ci = camera_indices[k]
        pi = point_indices[k]
        q = cam_params[ci, :4]
        C = cam_params[ci, 4:7].reshape(3, 1)
        R = Rot.from_quat(q).as_matrix()
        P = K @ R @ np.hstack((np.eye(3), -C))
        Xh = np.append(X[pi], 1.0)
        xp = P @ Xh;  xp = xp[:2] / xp[2]
        res[2*k] = observations[k, 0] - xp[0]
        res[2*k + 1] = observations[k, 1] - xp[1]
    return res


# ─────────────────────────────────────────────────────────────────────────────
#  Jacobian sparsity helpers
# ─────────────────────────────────────────────────────────────────────────────

def _build_sparsity_all(n_cams, n_pts, camera_indices, point_indices):
    """Sparsity for full (all-free) case: (2M) × (7I + 3J)."""
    M = len(camera_indices)
    n_params = n_cams * 7 + n_pts * 3
    A = lil_matrix((2 * M, n_params), dtype=np.int8)
    for k, (ci, pi) in enumerate(zip(camera_indices, point_indices)):
        col_cam = 7 * ci
        col_pt = n_cams * 7 + 3 * pi
        A[2*k, col_cam : col_cam + 7] = 1
        A[2*k + 1, col_cam : col_cam + 7] = 1
        A[2*k, col_pt : col_pt + 3] = 1
        A[2*k + 1, col_pt : col_pt + 3] = 1
    return A.tocsr()


def _build_sparsity_frozen(n_free_cams, n_pts, camera_indices, point_indices):
    """
    Sparsity for freeze_cam0 case.

    Free parameter vector layout:
        [ cam_1 (7) | cam_2 (7) | … | cam_{I-1} (7) | pt_0 (3) | … ]
    Total columns = 7*(I-1) + 3*J.
    Observations for camera 0 contribute zero Jacobian columns in the
    free-param space (cam0 is constant), but still appear as residual rows.
    """
    M = len(camera_indices)
    n_params = n_free_cams * 7 + n_pts * 3
    A = lil_matrix((2 * M, n_params), dtype=np.int8)
    for k, (ci, pi) in enumerate(zip(camera_indices, point_indices)):
        col_pt = n_free_cams * 7 + 3 * pi
        A[2*k, col_pt : col_pt + 3] = 1
        A[2*k + 1, col_pt : col_pt + 3] = 1
        if ci >= 1:                          # ci==0 is frozen → no cam columns
            col_cam = 7 * (ci - 1)
            A[2*k, col_cam : col_cam + 7] = 1
            A[2*k + 1, col_cam : col_cam + 7] = 1
    return A.tocsr()

# ─────────────────────────────────────────────────────────────────────────────
#  Main public function
# ─────────────────────────────────────────────────────────────────────────────

def bundle_adjustment(K:                np.ndarray,
                      camera_params:    np.ndarray,
                      X_world:          np.ndarray,
                      camera_indices:   np.ndarray,
                      point_indices:    np.ndarray,
                      observations:     np.ndarray,
                      visibility_matrix: np.ndarray,
                      freeze_cam0:      bool = True):
    """
    Sparse Bundle Adjustment.

    Parameters
    ----------
    K                : (3, 3)
    camera_params    : (I, 7)   [qx, qy, qz, qw, Cx, Cy, Cz]
    X_world          : (J, 3)
    camera_indices   : (M,)     0-based camera index per observation
    point_indices    : (M,)     0-based point  index per observation
    observations     : (M, 2)
    visibility_matrix: (I, J)
    freeze_cam0      : bool     fix camera 0 to remove gauge freedom

    Returns
    -------
    C_opt_list, R_opt_list, X_opt
    """
    n_cams = len(camera_params)
    n_pts  = len(X_world)
    M = len(observations)
    print(f"  BA: {n_cams} cameras | {n_pts} points | {M} observations")
    assert visibility_matrix.shape == (n_cams, n_pts)

    if freeze_cam0 and n_cams > 1:
        cam0_fixed = camera_params[0].copy()    # (7,) – never modified
        n_free = n_cams - 1                 # cameras 1..I-1 are free

        def _res_frozen(params):
            """Residuals when cam0 is frozen."""
            cam_free = params[:n_free * 7].reshape(n_free, 7)
            X_ = params[n_free * 7:].reshape(n_pts, 3)
            # Reconstruct full cam array: [cam0_fixed | cam1..cam_{I-1}]
            cam_all  = np.vstack([cam0_fixed[None, :], cam_free])
            res = np.empty(2 * M)
            for k in range(M):
                ci = camera_indices[k]
                pi = point_indices[k]
                q = cam_all[ci, :4]
                C = cam_all[ci, 4:7].reshape(3, 1)
                R = Rot.from_quat(q).as_matrix()
                P = K @ R @ np.hstack((np.eye(3), -C))
                Xh = np.append(X_[pi], 1.0)
                xp = P @ Xh;  xp = xp[:2] / xp[2]
                res[2*k] = observations[k, 0] - xp[0]
                res[2*k + 1] = observations[k, 1] - xp[1]
            return res

        sparsity = _build_sparsity_frozen(n_free, n_pts,
                                          camera_indices, point_indices)
        p0 = np.concatenate([camera_params[1:].ravel(), X_world.ravel()])

        result = least_squares(
            _res_frozen, p0,
            jac_sparsity=sparsity,
            verbose=0, x_scale='jac',
            ftol=1e-4, gtol=1e-6,
            method='trf', max_nfev=500)

        cam_free_opt = result.x[:n_free * 7].reshape(n_free, 7)
        X_opt = result.x[n_free * 7:].reshape(n_pts, 3)
        cam_opt = np.vstack([cam0_fixed[None, :], cam_free_opt])

    else:
        sparsity = _build_sparsity_all(n_cams, n_pts, camera_indices, point_indices)
        result = least_squares(
            _residuals,
            _pack(camera_params, X_world),
            jac_sparsity=sparsity,
            verbose=0, x_scale='jac',
            ftol=1e-4, gtol=1e-6,
            method='trf', max_nfev=500,
            args=(n_cams, n_pts, K, camera_indices, point_indices, observations))
        cam_opt, X_opt = _unpack(result.x, n_cams, n_pts)

    print(f"  BA cost: {result.cost:.4f} | optimality: {result.optimality:.2e}")

    C_opt_list = [cam_opt[i, 4:7] for i in range(n_cams)]
    R_opt_list = [Rot.from_quat(cam_opt[i, :4]).as_matrix() for i in range(n_cams)]
    return C_opt_list, R_opt_list, X_opt
