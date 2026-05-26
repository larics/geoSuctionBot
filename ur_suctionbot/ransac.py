"""RANSAC suction quality scoring.

For each point, all neighbours within a physically-sized sphere (radius =
cup radius in metres) are collected. Random triplets of neighbours are
sampled and plane hypotheses are tested; the hypothesis with the most
inliers wins.

Final score: flatness x approach_alignment
"""

import sys
sys.modules.setdefault("open3d.ml", type(sys)("open3d.ml"))
import numpy as np
import open3d as o3d

FLATNESS_MODE = "rms_mm" # "rms_mm" or "inlier_ratio"
SEAL_TOL_MM   = 2.0   # max RMS surface deviation (mm) a cup can still seal over.

def score_ransac(
    xyz: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    H: int,
    W: int,
    win: int,
    cup_size_mm: float | None,
    iters: int,
    tol_mm: float,
    approach: np.ndarray,
    fx: float,
    theta_max_deg: float = 15.0,
    band_deg: float = 5.0,
) -> np.ndarray:
    import cv2, time
    t0 = time.perf_counter()

    def tilt_feasibility(normals, approach, theta_max_deg=15.0, band_deg=5.0):
        """Soft-shoulder tilt term in [0,1]: ~1 within the cup's tilt capability,
        rolls off across +/- band_deg around theta_max_deg, exactly 0 past it.
        angle = arccos(|normal . approach|), the surface tilt from the approach axis."""
        a = approach / (np.linalg.norm(approach) + 1e-9)
        cos_t = np.clip(np.abs(normals @ a), -1.0, 1.0)
        angle = np.degrees(np.arccos(cos_t))
        lo = theta_max_deg - band_deg
        hi = theta_max_deg + band_deg
        t  = np.clip((angle - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        s  = t * t * (3.0 - 2.0 * t)
        return (1.0 - s).astype(np.float32) 

    if cup_size_mm is not None:
        radius = (cup_size_mm / 2.0) / 1000.0
    else:
        med_z  = float(np.median(xyz[:, 2]))
        radius = (win / 2.0) * med_z / fx

    dist_thr = tol_mm / 1000.0
    min_nb   = 20
    n        = len(xyz)
    rng      = np.random.default_rng(42)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    tree = o3d.geometry.KDTreeFlann(pcd)

    nb_lists = []
    for i in range(n):
        _, idx, _ = tree.search_radius_vector_3d(xyz[i], radius)
        nb_lists.append(list(idx))

    flatness     = np.zeros(n, dtype=np.float32)
    best_normals = np.zeros((n, 3), dtype=np.float32)
    best_normals[:, 2] = 1.0

    for i in range(n):
        idx = nb_lists[i]
        m   = len(idx)
        if m < min_nb:
            continue

        nb   = xyz[idx]

        tri   = rng.integers(0, m, size=(iters, 3))
        s0   = nb[tri[:, 0]]                            # (iters, 3) anchor points
        v1   = nb[tri[:, 1]] - s0
        v2   = nb[tri[:, 2]] - s0
        nrms  = np.cross(v1, v2)
        lens  = np.linalg.norm(nrms, axis=1)
        valid = lens > 1e-9
        if not valid.any():
            continue
        nrms = nrms[valid] / lens[valid, None]
        s0   = s0[valid]                                

        diff   = nb[None, :, :] - s0[:, None, :] 
        dists  = np.abs(np.einsum('hjc,hc->hj', diff, nrms))
        counts = (dists < dist_thr).sum(axis=1)
        best_h = int(np.argmax(counts))
 
        best_n = nrms[best_h]
        if np.dot(best_n, approach) < 0:
            best_n = -best_n
        best_normals[i] = best_n

        if FLATNESS_MODE == "rms_mm":
            # Absolute flatness: RMS deviation of inliers from the winning plane.
            d_best = dists[best_h]
            inliers = d_best[d_best < dist_thr]
            if len(inliers) >= 3:
                rms_mm = float(np.sqrt(np.mean(inliers ** 2)) * 1000.0)
            else:
                rms_mm = SEAL_TOL_MM  # too few inliers -> treat as unsealed
            flatness[i] = np.clip(1.0 - rms_mm / SEAL_TOL_MM, 0.0, 1.0)
        else:  # "inlier_ratio" — original report eq. (5)
            flatness[i] = counts[best_h] / m

    feas = tilt_feasibility(best_normals, approach, theta_max_deg, band_deg)
    scores = (flatness * feas).astype(np.float32)

    # Soft edge penalty — weight linearly from 0 at the object boundary
    # up to 1.0 at one cup radius distance from the edge.
    valid_mask       = np.zeros((H, W), dtype=np.uint8)
    valid_mask[v, u] = 1
    dist_map         = cv2.distanceTransform(valid_mask, cv2.DIST_L2, 5)
    med_z            = float(np.median(xyz[:, 2]))
    radius_px        = (radius * fx) / med_z
    weight           = (dist_map[v, u] / radius_px).clip(0.0, 1.0).astype(np.float32)
    scores           = scores * weight

    return scores