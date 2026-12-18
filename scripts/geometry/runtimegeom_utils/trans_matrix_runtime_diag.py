# _*_ coding: utf-8 _*_
# @Time    :2022/12/7 16:38
# @Author  :LiuZhihao
# @File    :trans_matrix_patched_v2_20260121.py
#
# Notes (v2-fix):
# - Fix UnboundLocalError: always assign `f` in all branches.
# - Make `f_last` safe when None.
# - Make global matching robust when matching() returns int/0/degenerate.
# - Import the *v2 patched* matching module to avoid version drift.

import numpy as np
import cv2

# IMPORTANT: keep this aligned with your main script imports
from .matching_pure_patched_v2_20260121 import matching, calculate_cent_corner_pst


def _is_valid_H(H) -> bool:
    """Basic validity check for a homography-like 3x3 matrix."""
    if H is None:
        return False
    if isinstance(H, int):
        return False
    H = np.asarray(H)
    if H.shape != (3, 3):
        return False
    if not np.isfinite(H).all():
        return False
    if np.allclose(H, 0):
        return False
    # avoid near-singular matrices
    try:
        det = float(np.linalg.det(H))
    except Exception:
        return False
    if abs(det) < 1e-10:
        return False
    return True


def _normalize_H(H: np.ndarray) -> np.ndarray:
    """Normalize H so that H[2,2]=1 when possible."""
    H = np.asarray(H, dtype=np.float64)
    if H.shape != (3, 3):
        return H
    if abs(H[2, 2]) > 1e-12 and np.isfinite(H[2, 2]):
        H = H / H[2, 2]
    return H


def supp_compute_transf_matrix(
    pts_src,
    pts_dst,
    f_last,
    image11,
    image22,
    min_points=5,
    ransac_thresh=5.0,
    ema_alpha=1.0,
    enable_global_matching=False,
):
    """
    Compute homography between two views.
    Priority:
      1) local homography from matched tracks (RANSAC) if enough points
      2) robust global matching fallback
      3) fallback to f_last (or identity)
    """
    # Preserve the estimator state needed to interpret the runtime matrix offline.
    original_valid = _is_valid_H(f_last)
    # always make f_last safe
    if f_last is None or not _is_valid_H(f_last):
        f_last = np.eye(3, dtype=np.float64)

    # Convert to float32 arrays for OpenCV
    pts_src_arr = np.asarray(pts_src, dtype=np.float32) if pts_src is not None else np.empty((0, 2), np.float32)
    pts_dst_arr = np.asarray(pts_dst, dtype=np.float32) if pts_dst is not None else np.empty((0, 2), np.float32)

    f = None
    f_candidate = None
    status = None

    # ---- 1) Local RANSAC homography ----
    if len(pts_src_arr) >= int(min_points) and len(pts_dst_arr) >= int(min_points):
        try:
            f_candidate, status = cv2.findHomography(pts_src_arr, pts_dst_arr, cv2.RANSAC, float(ransac_thresh))
        except Exception:
            f_candidate = None

        if _is_valid_H(f_candidate):
            f_candidate = _normalize_H(f_candidate)

            # EMA smoothing (optional)
            if ema_alpha is not None and float(ema_alpha) < 1.0:
                a = float(ema_alpha)
                f_candidate = a * f_candidate + (1.0 - a) * f_last
                f_candidate = _normalize_H(f_candidate)

            f = f_candidate

    # ---- 2) Global matching fallback ----
    if not _is_valid_H(f):
        if not enable_global_matching:
            # Speed-first: when local homography is unavailable, reuse last valid transform.
            f = f_last.copy()
        else:
            # Try multiple global match attempts (your original idea), then pick a stable one.
            Ms = []
            for _ in range(3):
                try:
                    M = matching(image11, image22)
                except Exception:
                    M = None
                if _is_valid_H(M):
                    Ms.append(_normalize_H(M))

            if len(Ms) == 0:
                f = f_last.copy()
            elif len(Ms) == 1:
                # accept if close to last, otherwise blend a bit (safer)
                M = Ms[0]
                # cosine similarity on flattened vectors
                cos = float(M.reshape(-1).dot(f_last.reshape(-1)) / (np.linalg.norm(M) * np.linalg.norm(f_last) + 1e-12))
                if cos > 0.99:
                    f = M
                else:
                    f = 0.75 * f_last + 0.25 * M
                    f = _normalize_H(f)
            else:
                # choose the candidate most consistent with f_last
                scores = []
                for M in Ms:
                    cos = float(M.reshape(-1).dot(f_last.reshape(-1)) / (np.linalg.norm(M) * np.linalg.norm(f_last) + 1e-12))
                    scores.append(cos)
                best = int(np.argmax(scores))
                f = Ms[best]

# finalize
    if not _is_valid_H(f):
        f = f_last.copy()

    inliers = int(np.asarray(status).sum()) if status is not None else None
    n_points = int(len(pts_src_arr))
    source = 'ransac_ema' if _is_valid_H(f_candidate) and ema_alpha is not None and float(ema_alpha) < 1.0 else (
        'ransac' if _is_valid_H(f_candidate) else ('reuse_previous' if original_valid else 'identity_fallback'))
    supp_compute_transf_matrix.last_diag = {
        'source': source,
        'n_points': n_points,
        'inliers': inliers,
        'inlier_ratio': (float(inliers) / n_points if inliers is not None and n_points else None),
        'updated': bool(_is_valid_H(f_candidate)),
    }

    f_last = f.copy()
    return f, f_last


supp_compute_transf_matrix.last_diag = {
    'source': 'uninitialized', 'n_points': 0, 'inliers': None,
    'inlier_ratio': None, 'updated': False,
}


def global_compute_transf_matrix(pts_src, pts_dst, f_last, image11, image22):
    """Always use global matching with robust fallback."""
    if f_last is None or not _is_valid_H(f_last):
        f_last = np.eye(3, dtype=np.float64)

    try:
        M = matching(image11, image22)
    except Exception:
        M = None

    if _is_valid_H(M):
        f = _normalize_H(M)
        f_last = f.copy()
    else:
        f = f_last.copy()

    return f, f_last


def local_compute_transf_matrix(pts_src, pts_dst, f_last, image11, image22):
    """Local RANSAC homography with fallback."""
    if f_last is None or not _is_valid_H(f_last):
        f_last = np.eye(3, dtype=np.float64)

    pts_src_arr = np.asarray(pts_src, dtype=np.float32) if pts_src is not None else np.empty((0, 2), np.float32)
    pts_dst_arr = np.asarray(pts_dst, dtype=np.float32) if pts_dst is not None else np.empty((0, 2), np.float32)

    f = None
    if len(pts_src_arr) >= 4 and len(pts_dst_arr) >= 4:
        try:
            f_candidate, status = cv2.findHomography(pts_src_arr, pts_dst_arr, cv2.RANSAC, 5.0)
        except Exception:
            f_candidate = None
        if _is_valid_H(f_candidate):
            f = _normalize_H(f_candidate)

    if not _is_valid_H(f):
        f = f_last.copy()
    else:
        f_last = f.copy()

    return f, f_last
