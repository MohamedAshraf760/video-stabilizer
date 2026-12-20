import argparse
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)


def resize_max_dim(image: np.ndarray, max_dim: int) -> np.ndarray:
    """Downscale image so its longest side <= max_dim."""
    h, w = image.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return image.copy()
    scale = max_dim / float(largest)
    return cv2.resize(
        image,
        (max(2, int(round(w * scale))), max(2, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def compute_psnr(a_u8: np.ndarray, b_u8: np.ndarray) -> float:
    """Compute PSNR (dB) between two uint8 frames (capped at 60 dB when identical)."""
    diff = a_u8.astype(np.float64) - b_u8.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse < 1e-12:
        return 60.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def centered_rigid_3x3(dx: float, dy: float, da: float, cx: float, cy: float) -> np.ndarray:
    """Build 3x3 rigid transform rotating by da around (cx, cy) then translating by (dx, dy)."""
    cos_a = float(np.cos(da))
    sin_a = float(np.sin(da))
    return np.array(
        [
            [cos_a, -sin_a, dx + cx - (cos_a * cx - sin_a * cy)],
            [sin_a,  cos_a, dy + cy - (sin_a * cx + cos_a * cy)],
            [0.0,    0.0,   1.0],
        ],
        dtype=np.float64,
    )


def zoom_3x3(scale: float, cx: float, cy: float) -> np.ndarray:
    """Build 3x3 uniform zoom matrix centered at (cx, cy)."""
    return np.array(
        [
            [scale, 0.0,   cx * (1.0 - scale)],
            [0.0,   scale, cy * (1.0 - scale)],
            [0.0,   0.0,   1.0],
        ],
        dtype=np.float64,
    )


def estimate_step_motion(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    max_corners: int = 300,
    quality_level: float = 0.01,
    min_distance: int = 20,
    block_size: int = 3,
    fb_max_err: float = 1.5,
    ransac_thresh: float = 3.0,
    min_inliers: int = 12,
) -> Tuple[float, float, float, dict]:
    """Track Shi-Tomasi corners with FB-checked PyrLK and fit a center-referenced similarity step."""
    h, w = prev_gray.shape
    cx, cy = w / 2.0, h / 2.0
    p0 = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=max_corners,
        qualityLevel=quality_level,
        minDistance=min_distance,
        blockSize=block_size,
    )
    empty_info = {
        "detected": 0 if p0 is None else int(len(p0)),
        "fb_kept": 0,
        "inliers": 0,
        "inlier_pct": 0.0,
        "scale_est": 1.0,
        "valid": False,
        "p0": None,
        "p1": None,
        "fb_ok": None,
        "inlier_mask": None,
    }
    if p0 is None or len(p0) < min_inliers:
        return 0.0, 0.0, 0.0, empty_info

    p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, p0, None, **LK_PARAMS)
    if p1 is None or st_fwd is None:
        return 0.0, 0.0, 0.0, empty_info

    p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, p1, None, **LK_PARAMS)
    if p0_back is None or st_bwd is None:
        return 0.0, 0.0, 0.0, empty_info

    fb_err = np.linalg.norm((p0 - p0_back).reshape(-1, 2), axis=1)
    fb_ok = (st_fwd.ravel() == 1) & (st_bwd.ravel() == 1) & (fb_err <= fb_max_err)
    fb_kept = int(np.sum(fb_ok))
    if fb_kept < min_inliers:
        empty_info["fb_kept"] = fb_kept
        return 0.0, 0.0, 0.0, empty_info

    src_pts = p0[fb_ok]
    dst_pts = p1[fb_ok]
    M, inliers = cv2.estimateAffinePartial2D(
        src_pts,
        dst_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_thresh,
        maxIters=2000,
        confidence=0.99,
        refineIters=10,
    )
    if M is None or inliers is None:
        empty_info["fb_kept"] = fb_kept
        return 0.0, 0.0, 0.0, empty_info

    inlier_mask = inliers.ravel().astype(bool)
    n_inliers = int(np.sum(inlier_mask))
    if n_inliers < min_inliers:
        empty_info["fb_kept"] = fb_kept
        empty_info["inliers"] = n_inliers
        return 0.0, 0.0, 0.0, empty_info

    # Re-center step transform around (cx, cy) to decouple roll from translation
    M_3x3 = np.vstack([M.astype(np.float64), [0.0, 0.0, 1.0]])
    T_to_orig = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]])
    T_from_orig = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]])
    M_centered = T_to_orig @ M_3x3 @ T_from_orig

    dx = float(M_centered[0, 2])
    dy = float(M_centered[1, 2])
    da = float(np.arctan2(M_centered[1, 0], M_centered[0, 0]))
    scale_est = float(np.hypot(M_centered[0, 0], M_centered[1, 0]))

    info = {
        "detected": int(len(p0)),
        "fb_kept": fb_kept,
        "inliers": n_inliers,
        "inlier_pct": 100.0 * n_inliers / float(len(p0)),
        "scale_est": scale_est,
        "valid": True,
        "p0": p0,
        "p1": p1,
        "fb_ok": fb_ok,
        "inlier_mask": inlier_mask,
    }
    return dx, dy, da, info


def gaussian_smooth_1d(sig: np.ndarray, radius: int) -> np.ndarray:
    """Zero-phase edge-padded Gaussian smoothing filter."""
    if radius <= 0 or len(sig) < 3:
        return sig.copy()
    sigma = max(radius / 2.5, 1.0)
    t = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (t / sigma) ** 2)
    kernel /= np.sum(kernel)
    padded = np.pad(sig, (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def kalman_smooth_1d(z: np.ndarray, q: float, r: float) -> np.ndarray:
    """Causal 1D constant-position Kalman filter (zero lookahead)."""
    out = np.empty_like(z, dtype=np.float64)
    x_hat = float(z[0])
    p = 1.0
    out[0] = x_hat
    for i in range(1, len(z)):
        p_pred = p + q
        k_gain = p_pred / (p_pred + r)
        x_hat = x_hat + k_gain * (float(z[i]) - x_hat)
        p = (1.0 - k_gain) * p_pred
        out[i] = x_hat
    return out


def solve_min_zoom(corrections: np.ndarray, w: int, h: int, max_zoom: float) -> Tuple[float, int]:
    """Find minimum centered uniform zoom hiding borders across all frames (binary search)."""
    cx, cy = w / 2.0, h / 2.0
    vp = np.array(
        [[0.0, w - 1.0, w - 1.0, 0.0], [0.0, 0.0, h - 1.0, h - 1.0], [1.0, 1.0, 1.0, 1.0]],
        dtype=np.float64,
    )

    def frame_fits(cdx: float, cdy: float, cda: float, s: float) -> bool:
        M = zoom_3x3(s, cx, cy) @ centered_rigid_3x3(cdx, cdy, cda, cx, cy)
        M_inv = np.linalg.inv(M)
        src = M_inv @ vp
        xs, ys = src[0], src[1]
        return bool(
            (xs >= 0.5).all() and (xs <= w - 1.5).all() and (ys >= 0.5).all() and (ys <= h - 1.5).all()
        )

    global_s = 1.0
    capped_frames = 0
    for cdx, cdy, cda in corrections:
        if frame_fits(float(cdx), float(cdy), float(cda), 1.0):
            continue
        if not frame_fits(float(cdx), float(cdy), float(cda), max_zoom):
            global_s = max_zoom
            capped_frames += 1
            continue
        lo, hi = 1.0, max_zoom
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            if frame_fits(float(cdx), float(cdy), float(cda), mid):
                hi = mid
            else:
                lo = mid
        global_s = max(global_s, hi)
    return float(global_s), capped_frames


def draw_flow_vis(frame: np.ndarray, info: dict) -> np.ndarray:
    """Draw FB/RANSAC-verified optical flow vectors (green inliers, red rejected)."""
    canvas = frame.copy()
    p0, p1, fb_ok, inl_sub = info["p0"], info["p1"], info["fb_ok"], info["inlier_mask"]
    if p0 is None or p1 is None or fb_ok is None or inl_sub is None:
        return canvas

    p0_2d = p0.reshape(-1, 2)
    p1_2d = p1.reshape(-1, 2)
    full_inlier = np.zeros(len(p0_2d), dtype=bool)
    full_inlier[fb_ok] = inl_sub

    for i in range(len(p0_2d)):
        x0, y0 = int(round(p0_2d[i, 0])), int(round(p0_2d[i, 1]))
        x1, y1 = int(round(p1_2d[i, 0])), int(round(p1_2d[i, 1]))
        if full_inlier[i]:
            cv2.line(canvas, (x0, y0), (x1, y1), (0, 230, 80), 2, cv2.LINE_AA)
            cv2.circle(canvas, (x1, y1), 3, (0, 255, 160), -1, cv2.LINE_AA)
        else:
            cv2.circle(canvas, (x0, y0), 3, (40, 60, 255), -1, cv2.LINE_AA)
    return canvas


def make_tile(img: np.ndarray, title: str, tile_w: int = 480, tile_h: int = 300) -> np.ndarray:
    """Letterbox image into a uniform tile with a labeled header bar."""
    bar_h = 34
    canvas = np.full((tile_h + bar_h, tile_w, 3), 24, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (tile_w, bar_h), (42, 42, 42), -1)
    cv2.putText(
        canvas, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA
    )

    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
    ih, iw = bgr.shape[:2]
    scale = min(tile_w / float(iw), tile_h / float(ih))
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    resized = cv2.resize(
        bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    )
    x0 = (tile_w - nw) // 2
    y0 = bar_h + (tile_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def render_curve_tile(
    title: str,
    series_list: List[Tuple[np.ndarray, Tuple[int, int, int], str, int]],
    tile_w: int = 480,
    tile_h: int = 250,
    x_label: str = "Frame",
) -> np.ndarray:
    """Render multi-series line chart directly in OpenCV."""
    bar_h = 34
    canvas = np.full((tile_h + bar_h, tile_w, 3), 20, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (tile_w, bar_h), (42, 42, 42), -1)
    cv2.putText(
        canvas, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA
    )

    left, right, top, bottom = 48, 14, 24, 28
    x0, y0 = left, bar_h + top
    x1, y1 = tile_w - right, bar_h + tile_h - bottom
    pw, ph = x1 - x0, y1 - y0
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (28, 28, 34), -1)

    all_vals = np.concatenate([s[0].ravel() for s in series_list if len(s[0]) > 0])
    vmin, vmax = float(np.min(all_vals)), float(np.max(all_vals))
    if vmax - vmin < 1e-6:
        vmin -= 1.0
        vmax += 1.0
    else:
        pad = 0.08 * (vmax - vmin)
        vmin -= pad
        vmax += pad

    for frac in (0.0, 0.5, 1.0):
        gy = int(round(y1 - frac * ph))
        val = vmin + frac * (vmax - vmin)
        cv2.line(canvas, (x0, gy), (x1, gy), (52, 52, 60), 1)
        lbl = f"{val:.1f}" if abs(vmax - vmin) >= 2.0 else f"{val:.2f}"
        cv2.putText(
            canvas, lbl, (4, gy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (185, 185, 195), 1, cv2.LINE_AA
        )

    max_n = max(len(s[0]) for s in series_list)
    for vals, color, _, thick in series_list:
        n = len(vals)
        if n < 2:
            continue
        xs = np.round(x0 + np.arange(n) * ((pw - 1) / float(max(max_n - 1, 1)))).astype(np.int32)
        ys = np.round(y1 - ((vals - vmin) / (vmax - vmin)) * (ph - 1)).astype(np.int32)
        pts = np.column_stack([xs, ys]).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], False, color, thick, cv2.LINE_AA)

    cv2.rectangle(canvas, (x0, y0), (x1, y1), (110, 110, 120), 1)
    lx = x0 + 6
    for _, color, label, _ in series_list:
        cv2.line(canvas, (lx, y0 - 9), (lx + 14, y0 - 9), color, 2, cv2.LINE_AA)
        cv2.putText(
            canvas, label, (lx + 18, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 220, 228), 1, cv2.LINE_AA
        )
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
        lx += tw + 30

    cv2.putText(
        canvas, "0", (x0 - 3, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (185, 185, 195), 1, cv2.LINE_AA
    )
    cv2.putText(
        canvas, f"{x_label} ({max_n - 1})", (x1 - 72, y1 + 18),
        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (185, 185, 195), 1, cv2.LINE_AA
    )
    return canvas


def jitter_rms(sig: np.ndarray) -> float:
    """RMS of discrete 2nd derivative (acceleration / high-frequency shake)."""
    if len(sig) < 3:
        return 0.0
    acc = np.diff(sig, n=2)
    return float(np.sqrt(np.mean(acc * acc)))


def process_video(
    video_path: Path,
    out_dir: Path,
    max_dim: int = 800,
    max_frames: int = 240,
    max_corners: int = 300,
    quality_level: float = 0.01,
    min_distance: int = 20,
    block_size: int = 3,
    fb_max_err: float = 1.5,
    ransac_thresh: float = 3.0,
    min_inliers: int = 12,
    primary_smoother: str = "gaussian",
    gauss_radius: int = 15,
    kalman_q_trans: float = 0.10,
    kalman_r_trans: float = 4.00,
    kalman_q_rot: float = 2e-5,
    kalman_r_rot: float = 8e-4,
    max_zoom: float = 1.25,
) -> None:
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 1.0:
        fps = 30.0
    total_reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frames: List[np.ndarray] = []
    grays: List[np.ndarray] = []
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        resized = resize_max_dim(frame, max_dim)
        frames.append(resized)
        grays.append(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY))
    cap.release()

    n = len(frames)
    if n < 10:
        raise RuntimeError(f"Need at least 10 readable frames (got {n}).")

    h, w = frames[0].shape[:2]
    cx, cy = w / 2.0, h / 2.0

    steps = np.zeros((n - 1, 3), dtype=np.float64)
    inlier_pcts = np.zeros(n - 1, dtype=np.float64)
    inlier_counts = np.zeros(n - 1, dtype=np.int32)
    valid_steps = 0
    best_vis_idx = 0
    best_vis_score = -1.0
    best_vis_info: Optional[dict] = None

    for i in range(n - 1):
        dx, dy, da, info = estimate_step_motion(
            grays[i],
            grays[i + 1],
            max_corners=max_corners,
            quality_level=quality_level,
            min_distance=min_distance,
            block_size=block_size,
            fb_max_err=fb_max_err,
            ransac_thresh=ransac_thresh,
            min_inliers=min_inliers,
        )
        steps[i] = [dx, dy, da]
        inlier_pcts[i] = info["inlier_pct"]
        inlier_counts[i] = info["inliers"]
        if info["valid"]:
            valid_steps += 1
            disp_mag = float(np.hypot(dx, dy))
            score = info["inliers"] * (0.5 + min(disp_mag, 12.0) / 12.0)
            if score > best_vis_score:
                best_vis_score = score
                best_vis_idx = i
                best_vis_info = info

    raw_traj = np.zeros((n, 3), dtype=np.float64)
    raw_traj[1:] = np.cumsum(steps, axis=0)

    gauss_traj = np.column_stack([
        gaussian_smooth_1d(raw_traj[:, 0], gauss_radius),
        gaussian_smooth_1d(raw_traj[:, 1], gauss_radius),
        gaussian_smooth_1d(raw_traj[:, 2], gauss_radius),
    ])
    kalman_traj = np.column_stack([
        kalman_smooth_1d(raw_traj[:, 0], kalman_q_trans, kalman_r_trans),
        kalman_smooth_1d(raw_traj[:, 1], kalman_q_trans, kalman_r_trans),
        kalman_smooth_1d(raw_traj[:, 2], kalman_q_rot, kalman_r_rot),
    ])

    primary_traj = gauss_traj if primary_smoother.lower() == "gaussian" else kalman_traj
    corrections = primary_traj - raw_traj

    zoom_s, capped_frames = solve_min_zoom(corrections, w, h, max_zoom)
    crop_w = max(2, int(np.floor(w / zoom_s)))
    crop_h = max(2, int(np.floor(h / zoom_s)))
    cx0 = (w - crop_w) // 2
    cy0 = (h - crop_h) // 2
    cx1, cy1 = cx0 + crop_w, cy0 + crop_h

    stab_unzoomed: List[np.ndarray] = []
    stab_final: List[np.ndarray] = []
    Z = zoom_3x3(zoom_s, cx, cy)
    for i in range(n):
        cdx, cdy, cda = float(corrections[i, 0]), float(corrections[i, 1]), float(corrections[i, 2])
        C = centered_rigid_3x3(cdx, cdy, cda, cx, cy)
        unzoom = cv2.warpAffine(
            frames[i], C[:2, :], (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        final = cv2.warpAffine(
            frames[i], (Z @ C)[:2, :], (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        stab_unzoomed.append(unzoom)
        stab_final.append(final)

    itf_raw = np.zeros(n - 1, dtype=np.float64)
    itf_stab = np.zeros(n - 1, dtype=np.float64)
    for i in range(n - 1):
        itf_raw[i] = compute_psnr(frames[i][cy0:cy1, cx0:cx1], frames[i + 1][cy0:cy1, cx0:cx1])
        itf_stab[i] = compute_psnr(
            stab_unzoomed[i][cy0:cy1, cx0:cx1], stab_unzoomed[i + 1][cy0:cy1, cx0:cx1]
        )

    raw_acc = np.linalg.norm(np.diff(raw_traj[:, :2], n=2, axis=0), axis=1)
    gauss_acc = np.linalg.norm(np.diff(gauss_traj[:, :2], n=2, axis=0), axis=1)
    kalman_acc = np.linalg.norm(np.diff(kalman_traj[:, :2], n=2, axis=0), axis=1)

    rj_xy = float(np.sqrt(np.mean(raw_acc ** 2)))
    gj_xy = float(np.sqrt(np.mean(gauss_acc ** 2)))
    kj_xy = float(np.sqrt(np.mean(kalman_acc ** 2)))

    rj_deg = jitter_rms(np.degrees(raw_traj[:, 2]))
    gj_deg = jitter_rms(np.degrees(gauss_traj[:, 2]))
    kj_deg = jitter_rms(np.degrees(kalman_traj[:, 2]))

    stack_len = min(20, n)
    stack_start = max(0, min(n - stack_len, n // 3))
    raw_stack = np.mean(
        np.stack([frames[i][cy0:cy1, cx0:cx1].astype(np.float64) for i in range(stack_start, stack_start + stack_len)]),
        axis=0,
    ).astype(np.uint8)
    stab_stack = np.mean(
        np.stack([stab_unzoomed[i][cy0:cy1, cx0:cx1].astype(np.float64) for i in range(stack_start, stack_start + stack_len)]),
        axis=0,
    ).astype(np.uint8)
    raw_stack_lap = float(cv2.Laplacian(cv2.cvtColor(raw_stack, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    stab_stack_lap = float(cv2.Laplacian(cv2.cvtColor(stab_stack, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = video_path.stem
    stab_vid_path = out_dir / f"{stem}_stabilized.mp4"
    cmp_vid_path = out_dir / f"{stem}_compare.mp4"
    panel_path = out_dir / f"{stem}_panel.jpg"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    w_stab = cv2.VideoWriter(str(stab_vid_path), fourcc, fps, (w, h))
    w_cmp = cv2.VideoWriter(str(cmp_vid_path), fourcc, fps, (w * 2, h))
    if not w_stab.isOpened() or not w_cmp.isOpened():
        raise RuntimeError("Failed to open cv2.VideoWriter (mp4v).")

    for i in range(n):
        w_stab.write(stab_final[i])
        left = frames[i].copy()
        right = stab_final[i].copy()
        cv2.putText(left, "RAW", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(left, "RAW", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(right, "STABILIZED", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(right, "STABILIZED", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 255, 140), 2, cv2.LINE_AA)
        w_cmp.write(np.hstack([left, right]))
    w_stab.release()
    w_cmp.release()

    flow_img = draw_flow_vis(frames[best_vis_idx], best_vis_info) if best_vis_info else frames[0]
    row1 = np.hstack([
        make_tile(flow_img, f"1. LK Flow + RANSAC (f{best_vis_idx}, {inlier_pcts[best_vis_idx]:.0f}% inl)"),
        make_tile(raw_stack, f"2. {stack_len}-Frame Avg: Raw | Lap {raw_stack_lap:.0f}"),
        make_tile(stab_stack, f"3. {stack_len}-Frame Avg: Stabilized | Lap {stab_stack_lap:.0f}"),
    ])
    row2 = np.hstack([
        render_curve_tile(
            "4. X Trajectory (px)",
            [
                (raw_traj[:, 0], (160, 160, 170), "Raw", 2),
                (kalman_traj[:, 0], (255, 210, 60), "Kalman", 2),
                (gauss_traj[:, 0], (0, 220, 255), "Gauss", 2),
            ],
        ),
        render_curve_tile(
            "5. Y Trajectory (px)",
            [
                (raw_traj[:, 1], (160, 160, 170), "Raw", 2),
                (kalman_traj[:, 1], (255, 210, 60), "Kalman", 2),
                (gauss_traj[:, 1], (0, 220, 255), "Gauss", 2),
            ],
        ),
        render_curve_tile(
            "6. Roll Angle (deg)",
            [
                (np.degrees(raw_traj[:, 2]), (160, 160, 170), "Raw", 2),
                (np.degrees(kalman_traj[:, 2]), (255, 210, 60), "Kalman", 2),
                (np.degrees(gauss_traj[:, 2]), (0, 220, 255), "Gauss", 2),
            ],
        ),
    ])
    row3 = np.hstack([
        render_curve_tile(
            "7. ITF Consecutive PSNR (dB)",
            [
                (itf_raw, (160, 160, 170), "Raw", 2),
                (itf_stab, (90, 240, 110), "Stab", 2),
            ],
            x_label="Step",
        ),
        render_curve_tile(
            "8. Translation Jitter |d2p/dt2| (px/f2)",
            [
                (raw_acc, (160, 160, 170), "Raw", 2),
                (kalman_acc, (255, 210, 60), "Kalman", 2),
                (gauss_acc, (0, 220, 255), "Gauss", 2),
            ],
            x_label="Step",
        ),
        render_curve_tile(
            "9. RANSAC Inlier Ratio (%)",
            [(inlier_pcts, (255, 170, 80), "Inlier %", 2)],
            x_label="Step",
        ),
    ])
    panel = np.vstack([row1, row2, row3])
    cv2.imwrite(str(panel_path), panel)

    elapsed = time.perf_counter() - t0
    lin_crop = 1.0 / zoom_s
    area_crop = lin_crop * lin_crop * 100.0
    mean_itf_raw = float(np.mean(itf_raw))
    mean_itf_stab = float(np.mean(itf_stab))
    xy_drop_g = 100.0 * (1.0 - gj_xy / max(rj_xy, 1e-9))
    xy_drop_k = 100.0 * (1.0 - kj_xy / max(rj_xy, 1e-9))
    ang_drop_g = 100.0 * (1.0 - gj_deg / max(rj_deg, 1e-9))
    ang_drop_k = 100.0 * (1.0 - kj_deg / max(rj_deg, 1e-9))

    print(f"\n=== {video_path.name} ===")
    print(
        f"Frames processed: {n} (reported: {total_reported}) | Res: {w}x{h} px @ {fps:.2f} fps "
        f"| Runtime: {elapsed:.2f}s ({n / max(elapsed, 1e-9):.1f} fps)"
    )
    print(
        f"Tracking: {valid_steps}/{n - 1} valid steps | Mean inliers: {np.mean(inlier_counts):.1f} "
        f"({np.mean(inlier_pcts):.1f}% of detected corners)"
    )
    print(
        f"Primary smoother: {primary_smoother} | Auto-zoom: {zoom_s:.3f}x "
        f"(linear crop ratio: {lin_crop:.3f}, area kept: {area_crop:.1f}%, capped frames: {capped_frames})"
    )
    print(
        f"Center-crop ITF (mean PSNR): Raw {mean_itf_raw:.2f} dB -> Stab {mean_itf_stab:.2f} dB "
        f"({mean_itf_stab - mean_itf_raw:+.2f} dB)"
    )
    print(
        f"Translation jitter RMS (px/f2): Raw {rj_xy:.2f} | "
        f"Kalman {kj_xy:.2f} ({xy_drop_k:.1f}% lower) | Gauss {gj_xy:.2f} ({xy_drop_g:.1f}% lower)"
    )
    print(
        f"Rotation jitter RMS (deg/f2):   Raw {rj_deg:.3f} | "
        f"Kalman {kj_deg:.3f} ({ang_drop_k:.1f}% lower) | Gauss {gj_deg:.3f} ({ang_drop_g:.1f}% lower)"
    )
    print(
        f"{stack_len}-frame temporal avg sharpness (Laplacian var): "
        f"Raw {raw_stack_lap:.1f} -> Stab {stab_stack_lap:.1f}"
    )
    print(f"Saved: {panel_path} | {stab_vid_path} | {cmp_vid_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stabilize handheld video using FB-checked PyrLK optical flow, RANSAC similarity, and Kalman/Gaussian smoothing."
    )
    parser.add_argument("--video", required=True, help="Path to input video file (.mp4/.mov/.avi).")
    parser.add_argument("--out-dir", default="outputs", help="Folder for saved videos and diagnostic panel.")
    parser.add_argument("--max-dim", type=int, default=800, help="Max frame side (px).")
    parser.add_argument("--max-frames", type=int, default=240, help="Max frames to process.")
    parser.add_argument("--max-corners", type=int, default=300, help="Max Shi-Tomasi corners per frame.")
    parser.add_argument("--quality-level", type=float, default=0.01, help="Shi-Tomasi quality threshold.")
    parser.add_argument("--min-distance", type=int, default=20, help="Min spacing between corners (px).")
    parser.add_argument("--block-size", type=int, default=3, help="Shi-Tomasi block size.")
    parser.add_argument("--fb-max-err", type=float, default=1.5, help="Forward-backward LK error cap (px).")
    parser.add_argument("--ransac-thresh", type=float, default=3.0, help="RANSAC reprojection threshold (px).")
    parser.add_argument("--min-inliers", type=int, default=12, help="Min RANSAC inliers per frame pair.")
    parser.add_argument(
        "--smoother",
        choices=["gaussian", "kalman"],
        default="gaussian",
        help="Primary trajectory smoother used to render stabilized video (default: gaussian).",
    )
    parser.add_argument("--gauss-radius", type=int, default=15, help="Half-window radius for Gaussian smoother.")
    parser.add_argument("--kalman-q-trans", type=float, default=0.10, help="Kalman translation process noise.")
    parser.add_argument("--kalman-r-trans", type=float, default=4.00, help="Kalman translation measurement noise.")
    parser.add_argument("--kalman-q-rot", type=float, default=2e-5, help="Kalman rotation process noise.")
    parser.add_argument("--kalman-r-rot", type=float, default=8e-4, help="Kalman rotation measurement noise.")
    parser.add_argument("--max-zoom", type=float, default=1.25, help="Upper cap on border-free auto-zoom factor.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_dim < 2:
        raise ValueError("--max-dim must be >= 2.")
    if args.max_frames < 10:
        raise ValueError("--max-frames must be >= 10.")
    if args.max_corners < 1 or args.min_inliers < 4:
        raise ValueError("--max-corners must be >= 1 and --min-inliers must be >= 4.")
    if not (0.0 < args.quality_level < 1.0):
        raise ValueError("--quality-level must be strictly between 0 and 1.")
    if args.fb_max_err <= 0 or args.ransac_thresh <= 0:
        raise ValueError("--fb-max-err and --ransac-thresh must be > 0.")
    if args.gauss_radius < 0 or args.max_zoom < 1.0:
        raise ValueError("--gauss-radius must be >= 0 and --max-zoom must be >= 1.0.")
    if min(args.kalman_q_trans, args.kalman_r_trans, args.kalman_q_rot, args.kalman_r_rot) <= 0:
        raise ValueError("All Kalman Q/R parameters must be > 0.")

    process_video(
        video_path=Path(args.video),
        out_dir=Path(args.out_dir),
        max_dim=args.max_dim,
        max_frames=args.max_frames,
        max_corners=args.max_corners,
        quality_level=args.quality_level,
        min_distance=args.min_distance,
        block_size=args.block_size,
        fb_max_err=args.fb_max_err,
        ransac_thresh=args.ransac_thresh,
        min_inliers=args.min_inliers,
        primary_smoother=args.smoother,
        gauss_radius=args.gauss_radius,
        kalman_q_trans=args.kalman_q_trans,
        kalman_r_trans=args.kalman_r_trans,
        kalman_q_rot=args.kalman_q_rot,
        kalman_r_rot=args.kalman_r_rot,
        max_zoom=args.max_zoom,
    )


if __name__ == "__main__":
    main()
