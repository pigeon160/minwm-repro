"""Phase 5 只读评测指标计算模块（纯 NumPy，零外网权重依赖，100% 确定性）。

锁定 4 维客观评测指标：
1. 驱逐边界冲击（Eviction Boundary Shock）：聚焦 [F_evict, F_evict + 5]（实跑为 F=77~82）的
   瞬时锐度谷值与运动 MAE 跳变峰值，防止全局均值掩盖 5 秒处的跨窗口闪屏/骤糊。
2. 清晰度保持率与视觉稳定性（Sharpness & Visual Stability）：前/后 20% 锐度保持率、
   锐度跌破 60% 帧数、亮度/饱和度漂移、黑帧/过曝/僵死帧审计。
3. 重访一致性（Revisit Consistency）：像素级 PSNR/SSIM 与抗微小里程计位移错位的
   低频/多尺度感知一致性（多尺度低频 SSIM + 平移容忍梯度/色彩余弦 + 4x4 空间色彩布局余弦）。
4. 硬件效率（Hardware Efficiency）：稳态 DiT FPS（剔除首块 TTFT）、首块 TTFT、
   DiT/VAE 峰值显存与耗时。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Latent <-> 像素帧索引映射（Wan2.1 3D Causal VAE 4x 时序压缩）
# ---------------------------------------------------------------------------


def pixel_idx_to_latent_idx(pixel_idx: int) -> int:
    """latent 0 -> pixel 0；latent i (i>=1) -> pixels [4i-3, 4i]。"""
    if pixel_idx <= 0:
        return 0
    return ((pixel_idx - 1) // 4) + 1


def latent_idx_to_pixel_range(latent_idx: int, total_pixel_frames: int) -> tuple[int, int]:
    """返回 latent_idx 对应的像素帧闭区间 [p_start, p_end]。"""
    if latent_idx <= 0:
        return 0, 0
    p_start = min(total_pixel_frames - 1, 1 + (latent_idx - 1) * 4)
    p_end = min(total_pixel_frames - 1, 4 * latent_idx)
    return p_start, p_end


# ---------------------------------------------------------------------------
# 基础图像统计与像素级指标
# ---------------------------------------------------------------------------


def rgb_to_luma(frames_u8: np.ndarray) -> np.ndarray:
    f = frames_u8.astype(np.float32)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def laplacian_variance(luma_hw: np.ndarray) -> float:
    if luma_hw.shape[0] < 3 or luma_hw.shape[1] < 3:
        return 0.0
    lap = (
        luma_hw[:-2, 1:-1]
        + luma_hw[2:, 1:-1]
        + luma_hw[1:-1, :-2]
        + luma_hw[1:-1, 2:]
        - 4.0 * luma_hw[1:-1, 1:-1]
    )
    return float(np.var(lap))


def compute_psnr(img_a_u8: np.ndarray, img_b_u8: np.ndarray) -> float:
    diff = img_a_u8.astype(np.float32) - img_b_u8.astype(np.float32)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-10:
        return 100.0
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


def _box_filter_2d(x: np.ndarray, k: int = 7) -> np.ndarray:
    """纯 NumPy 2D 均值滤波（基于积分图）。"""
    pad = k // 2
    xp = np.pad(x, ((pad, pad), (pad, pad)), mode="reflect")
    csum = np.pad(xp, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    h, w = x.shape
    s = csum[k : k + h, k : k + w] - csum[0:h, k : k + w] - csum[k : k + h, 0:w] + csum[0:h, 0:w]
    return s / float(k * k)


def _ssim_luma(ya: np.ndarray, yb: np.ndarray) -> float:
    k = 7 if min(ya.shape) >= 7 else 3
    if min(ya.shape) < 3:
        return 0.0
    mu_a = _box_filter_2d(ya, k)
    mu_b = _box_filter_2d(yb, k)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sigma_a2 = np.maximum(0.0, _box_filter_2d(ya * ya, k) - mu_a2)
    sigma_b2 = np.maximum(0.0, _box_filter_2d(yb * yb, k) - mu_b2)
    sigma_ab = _box_filter_2d(ya * yb, k) - mu_ab
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    num = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sigma_a2 + sigma_b2 + c2)
    return float(np.mean(num / (den + 1e-12)))


def compute_ssim(img_a_u8: np.ndarray, img_b_u8: np.ndarray) -> float:
    ya = rgb_to_luma(img_a_u8[None])[0]
    yb = rgb_to_luma(img_b_u8[None])[0]
    return _ssim_luma(ya, yb)


# ---------------------------------------------------------------------------
# 抗微小位移错位的低频 / 多尺度感知一致性（纯 NumPy）
# ---------------------------------------------------------------------------


def _area_downsample(arr: np.ndarray, factor: int) -> np.ndarray:
    """对 [H, W] 或 [H, W, C] 数组执行整数倍面积均值下采样。"""
    h, w = arr.shape[:2]
    f = max(1, min(factor, h // 4, w // 4))
    if f <= 1:
        return arr.astype(np.float32)
    nh = (h // f) * f
    nw = (w // f) * f
    cropped = arr[:nh, :nw].astype(np.float32)
    if arr.ndim == 2:
        return cropped.reshape(nh // f, f, nw // f, f).mean(axis=(1, 3))
    c = arr.shape[2]
    return cropped.reshape(nh // f, f, nw // f, f, c).mean(axis=(1, 3))


def _sobel_magnitude(luma_hw: np.ndarray) -> np.ndarray:
    """纯 NumPy Sobel 梯度幅值图，提取低频结构边缘。"""
    p = np.pad(luma_hw.astype(np.float32), ((1, 1), (1, 1)), mode="reflect")
    gx = (
        -p[:-2, :-2]
        + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2]
        + 2.0 * p[1:-1, 2:]
        - p[2:, :-2]
        + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2]
        - 2.0 * p[:-2, 1:-1]
        - p[:-2, 2:]
        + p[2:, :-2]
        + 2.0 * p[2:, 1:-1]
        + p[2:, 2:]
    )
    return np.sqrt(gx * gx + gy * gy + 1e-8)


def _cosine_sim(v1: np.ndarray, v2: np.ndarray) -> float:
    a = v1.reshape(-1).astype(np.float64)
    b = v2.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def _spatial_grid_color_descriptor(img_u8: np.ndarray, grid: int = 4) -> np.ndarray:
    """将图像划分为 grid x grid 空间网格，提取每格 RGB 均值与标准差拼接向量。"""
    f = img_u8.astype(np.float32) / 255.0
    h, w, _ = f.shape
    ys = np.linspace(0, h, grid + 1, dtype=int)
    xs = np.linspace(0, w, grid + 1, dtype=int)
    feats: list[np.ndarray] = []
    for r in range(grid):
        for c in range(grid):
            patch = f[ys[r] : max(ys[r] + 1, ys[r + 1]), xs[c] : max(xs[c] + 1, xs[c + 1])]
            feats.append(patch.mean(axis=(0, 1)))
            feats.append(patch.std(axis=(0, 1)))
    return np.concatenate(feats, axis=0)


def compute_shift_tolerant_revisit_metrics(img_a_u8: np.ndarray, img_b_u8: np.ndarray) -> dict[str, float]:
    """计算对微小相机里程计位移鲁棒的低频/多尺度感知一致性指标。

    包含 3 个互补子指标与 1 个综合得分（均在 [0, 1] 附近，越高越一致）：
    1. ms_lowfreq_ssim: 在 1/4、1/8、1/16 低频尺度上的平均 SSIM；
    2. shift_tolerant_cos: 在 1/16 粗尺度上提取 [归一化 RGB + Sobel 结构边缘]，
       并在 dy, dx in [-2, +2]（对应 480x832 原图约 ±32px 位移容差）内取最大零均值余弦相似度；
    3. color_layout_cos: 4x4 空间网格 RGB 均值+标准差布局向量的余弦相似度；
    4. perceptual_revisit_score: 0.45 * clip(ms_lowfreq_ssim, 0, 1)
                               + 0.35 * clip((shift_tolerant_cos + 1) / 2, 0, 1)
                               + 0.20 * clip(color_layout_cos, 0, 1)。
    """
    ya = rgb_to_luma(img_a_u8[None])[0]
    yb = rgb_to_luma(img_b_u8[None])[0]

    # 1) 多尺度低频 SSIM
    scales = (4, 8, 16)
    ms_vals: list[float] = []
    for s in scales:
        da = _area_downsample(ya, s)
        db = _area_downsample(yb, s)
        ms_vals.append(_ssim_luma(da, db))
    ms_lowfreq_ssim = float(np.mean(ms_vals))

    # 2) 平移容忍粗尺度结构+色彩特征余弦相似度
    coarse_factor = 16 if min(img_a_u8.shape[:2]) >= 128 else 4
    ca_rgb = _area_downsample(img_a_u8, coarse_factor) / 255.0
    cb_rgb = _area_downsample(img_b_u8, coarse_factor) / 255.0
    ca_edge = _sobel_magnitude(rgb_to_luma((ca_rgb * 255.0).astype(np.float32)[None])[0]) / 255.0
    cb_edge = _sobel_magnitude(rgb_to_luma((cb_rgb * 255.0).astype(np.float32)[None])[0]) / 255.0
    fa = np.concatenate([ca_rgb, ca_edge[..., None]], axis=-1)
    fb = np.concatenate([cb_rgb, cb_edge[..., None]], axis=-1)

    ch, cw, _ = fa.shape
    max_shift = 2 if min(ch, cw) >= 10 else 1
    best_cos = -1.0
    best_dy, best_dx = 0, 0
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            a_y0, a_y1 = max(0, dy), min(ch, ch + dy)
            b_y0, b_y1 = max(0, -dy), min(ch, ch - dy)
            a_x0, a_x1 = max(0, dx), min(cw, cw + dx)
            b_x0, b_x1 = max(0, -dx), min(cw, cw - dx)
            pa = fa[a_y0:a_y1, a_x0:a_x1]
            pb = fb[b_y0:b_y1, b_x0:b_x1]
            pa_zm = pa - pa.mean(axis=(0, 1), keepdims=True)
            pb_zm = pb - pb.mean(axis=(0, 1), keepdims=True)
            sim = _cosine_sim(pa_zm, pb_zm)
            if sim > best_cos:
                best_cos = sim
                best_dy, best_dx = dy, dx

    # 3) 4x4 空间色彩布局余弦相似度
    desc_a = _spatial_grid_color_descriptor(img_a_u8, grid=4)
    desc_b = _spatial_grid_color_descriptor(img_b_u8, grid=4)
    color_layout_cos = _cosine_sim(desc_a, desc_b)

    score = (
        0.45 * float(np.clip(ms_lowfreq_ssim, 0.0, 1.0))
        + 0.35 * float(np.clip((best_cos + 1.0) * 0.5, 0.0, 1.0))
        + 0.20 * float(np.clip(color_layout_cos, 0.0, 1.0))
    )
    return {
        "ms_lowfreq_ssim": round(ms_lowfreq_ssim, 4),
        "shift_tolerant_cos": round(best_cos, 4),
        "best_coarse_shift_yx": [int(best_dy), int(best_dx)],
        "color_layout_cos": round(color_layout_cos, 4),
        "perceptual_revisit_score": round(score, 4),
    }


# ---------------------------------------------------------------------------
# 单场景 4 维指标聚合
# ---------------------------------------------------------------------------


def compute_case_metrics(
    frames_u8: np.ndarray,
    *,
    local_attn_size: int,
    num_frame_per_block: int,
    revisit_latent_idx: int | None,
    pose_closure_err: float | None,
    block_timings: list[dict[str, Any]],
    dit_elapsed_sec: float,
    dit_peak_mem_gib: float,
    vae_elapsed_sec: float,
    vae_peak_mem_gib: float,
    eviction_window_offset: tuple[int, int] = (0, 5),
) -> dict[str, Any]:
    """计算单条评测用例的 4 维锁定指标与逐帧曲线。"""
    t_pix = int(frames_u8.shape[0])
    lumas = rgb_to_luma(frames_u8)
    frames_f = frames_u8.astype(np.float32)

    lap_vars: list[float] = []
    luma_means: list[float] = []
    sat_means: list[float] = []
    motion_maes: list[float] = [0.0]

    for i in range(t_pix):
        lap_vars.append(round(laplacian_variance(lumas[i]), 4))
        luma_means.append(round(float(np.mean(lumas[i])), 3))
        cmax = np.max(frames_f[i], axis=-1)
        cmin = np.min(frames_f[i], axis=-1)
        sat = (cmax - cmin) / (cmax + 1e-6)
        sat_means.append(round(float(np.mean(sat)), 4))
        if i > 0:
            motion_maes.append(round(float(np.mean(np.abs(frames_f[i] - frames_f[i - 1]))), 4))

    # 全黑/过曝/僵死帧审计
    frame_means = frames_f.mean(axis=(1, 2, 3))
    frame_maxs = frames_f.max(axis=(1, 2, 3))
    black_frames = [int(i) for i in range(t_pix) if frame_means[i] < 1.0 and frame_maxs[i] < 5.0]
    white_frames = [int(i) for i in range(t_pix) if frame_means[i] > 254.0]
    freeze_frames = [int(i) for i in range(1, t_pix) if motion_maes[i] < 0.3]

    # 清晰度保持率（维度 2）
    seg_len = max(1, t_pix // 5)
    early_lap = float(np.mean(lap_vars[:seg_len]))
    late_lap = float(np.mean(lap_vars[-seg_len:]))
    sharpness_retention_ratio = round(late_lap / max(early_lap, 1e-6), 4)
    blur_drop_frames = [int(i) for i, v in enumerate(lap_vars) if early_lap > 1e-3 and v < 0.6 * early_lap]

    # 驱逐边界冲击（维度 1）：自动定位首次 f_end > local_attn_size 的像素帧，默认窗口 [F_evict, F_evict+5] (= F=77~82)
    evict_pixel_start: int | None = None
    for p in range(t_pix):
        lat_i = pixel_idx_to_latent_idx(p)
        blk_i = lat_i // num_frame_per_block
        if local_attn_size != -1 and (blk_i + 1) * num_frame_per_block > local_attn_size:
            evict_pixel_start = p
            break

    if evict_pixel_start is not None:
        w_start = max(0, evict_pixel_start + int(eviction_window_offset[0]))
        w_end = min(t_pix - 1, evict_pixel_start + int(eviction_window_offset[1]))
        win_indices = list(range(w_start, w_end + 1))
        win_laps = [lap_vars[i] for i in win_indices]
        win_mots = [motion_maes[i] for i in win_indices]

        pre_start = max(0, evict_pixel_start - 16)
        pre_laps = lap_vars[pre_start:evict_pixel_start] or [early_lap]
        pre_mots = motion_maes[max(1, pre_start) : evict_pixel_start] or [1.0]
        pre_lap_mean = float(np.mean(pre_laps))
        pre_mot_mean = float(np.mean(pre_mots))

        lap_min_pos = int(np.argmin(win_laps))
        mot_max_pos = int(np.argmax(win_mots))
        evict_lap_min = float(win_laps[lap_min_pos])
        evict_mot_peak = float(win_mots[mot_max_pos])

        eviction_shock: dict[str, Any] = {
            "eviction_pixel_start": int(evict_pixel_start),
            "window_pixel_range": [int(w_start), int(w_end)],
            "pre_evict_lap_mean": round(pre_lap_mean, 4),
            "pre_evict_mot_mean": round(pre_mot_mean, 4),
            "lap_min": round(evict_lap_min, 4),
            "lap_min_frame": int(win_indices[lap_min_pos]),
            "lap_min_ratio_vs_pre": round(evict_lap_min / max(pre_lap_mean, 1e-6), 4),
            "lap_min_ratio_vs_early": round(evict_lap_min / max(early_lap, 1e-6), 4),
            "mot_mae_peak": round(evict_mot_peak, 4),
            "mot_mae_peak_frame": int(win_indices[mot_max_pos]),
            "mot_spike_ratio_vs_pre": round(evict_mot_peak / max(pre_mot_mean, 1e-6), 4),
        }
    else:
        eviction_shock = {
            "eviction_pixel_start": None,
            "window_pixel_range": None,
            "pre_evict_lap_mean": None,
            "pre_evict_mot_mean": None,
            "lap_min": None,
            "lap_min_frame": None,
            "lap_min_ratio_vs_pre": None,
            "lap_min_ratio_vs_early": None,
            "mot_mae_peak": None,
            "mot_mae_peak_frame": None,
            "mot_spike_ratio_vs_pre": None,
        }

    # 重访一致性（维度 3）
    revisit_consistency: dict[str, Any] | None = None
    if revisit_latent_idx is not None:
        p_start, p_end = latent_idx_to_pixel_range(revisit_latent_idx, t_pix)
        candidates = list(range(p_start, p_end + 1))
        psnrs = [compute_psnr(frames_u8[0], frames_u8[p]) for p in candidates]
        ssims = [compute_ssim(frames_u8[0], frames_u8[p]) for p in candidates]
        perceptuals = [compute_shift_tolerant_revisit_metrics(frames_u8[0], frames_u8[p]) for p in candidates]

        best_pix_pos = int(np.argmax(psnrs))
        best_perc_pos = int(np.argmax([p["perceptual_revisit_score"] for p in perceptuals]))
        best_perc = perceptuals[best_perc_pos]

        revisit_consistency = {
            "ref_pixel_idx": 0,
            "revisit_latent_idx": int(revisit_latent_idx),
            "revisit_pixel_range": [int(p_start), int(p_end)],
            "best_pixel_match_idx": int(candidates[best_pix_pos]),
            "psnr_best_db": round(float(psnrs[best_pix_pos]), 3),
            "ssim_best": round(float(ssims[best_pix_pos]), 4),
            "psnr_end_db": round(float(psnrs[-1]), 3),
            "ssim_end": round(float(ssims[-1]), 4),
            "best_perceptual_match_idx": int(candidates[best_perc_pos]),
            "ms_lowfreq_ssim": best_perc["ms_lowfreq_ssim"],
            "shift_tolerant_cos": best_perc["shift_tolerant_cos"],
            "best_coarse_shift_yx": best_perc["best_coarse_shift_yx"],
            "color_layout_cos": best_perc["color_layout_cos"],
            "perceptual_revisit_score": best_perc["perceptual_revisit_score"],
            "pose_closure_l_inf_err": round(float(pose_closure_err), 8) if pose_closure_err is not None else None,
        }

    # 硬件效率（维度 4）：区分首块 TTFT 与稳态 DiT FPS（block_idx >= 1）
    dit_ttft_ms = float(block_timings[0]["elapsed_ms"]) if block_timings else 0.0
    steady_blocks = [b for b in block_timings if int(b["block_idx"]) >= 1]
    if steady_blocks:
        steady_lat_frames = sum(int(b["frames"][1]) - int(b["frames"][0]) for b in steady_blocks)
        steady_pix_frames = steady_lat_frames * 4  # 非首块每个 latent 帧对应 4 像素帧
        steady_sec = sum(float(b["elapsed_ms"]) for b in steady_blocks) / 1000.0
        dit_steady_fps = round(steady_pix_frames / max(steady_sec, 1e-6), 3)
    else:
        dit_steady_fps = round(t_pix / max(dit_elapsed_sec, 1e-6), 3)

    hardware_efficiency = {
        "dit_elapsed_sec": round(float(dit_elapsed_sec), 3),
        "dit_ttft_ms": round(dit_ttft_ms, 2),
        "dit_steady_fps": dit_steady_fps,
        "dit_overall_fps": round(t_pix / max(float(dit_elapsed_sec), 1e-6), 3),
        "dit_peak_mem_gib": round(float(dit_peak_mem_gib), 3),
        "vae_elapsed_sec": round(float(vae_elapsed_sec), 3),
        "vae_peak_mem_gib": round(float(vae_peak_mem_gib), 3),
        "total_infer_sec": round(float(dit_elapsed_sec) + float(vae_elapsed_sec), 3),
    }

    sharpness_stability = {
        "laplacian_var_early_mean": round(early_lap, 4),
        "laplacian_var_late_mean": round(late_lap, 4),
        "sharpness_retention_ratio": sharpness_retention_ratio,
        "motion_mae_mean": round(float(np.mean(motion_maes[1:])) if t_pix > 1 else 0.0, 4),
        "motion_mae_max": round(float(np.max(motion_maes[1:])) if t_pix > 1 else 0.0, 4),
        "luma_mean_start": luma_means[0],
        "luma_mean_end": luma_means[-1],
        "luma_drift_abs": round(abs(luma_means[-1] - luma_means[0]), 3),
        "saturation_mean_start": sat_means[0],
        "saturation_mean_end": sat_means[-1],
        "saturation_drift_abs": round(abs(sat_means[-1] - sat_means[0]), 4),
        "blur_drop_frame_count": len(blur_drop_frames),
        "blur_drop_first_frame": blur_drop_frames[0] if blur_drop_frames else None,
        "first_vs_last_psnr_db": round(compute_psnr(frames_u8[0], frames_u8[-1]), 3),
        "first_vs_last_ssim": round(compute_ssim(frames_u8[0], frames_u8[-1]), 4),
    }

    return {
        "num_pixel_frames": t_pix,
        "resolution": [int(frames_u8.shape[1]), int(frames_u8.shape[2])],
        "eviction_shock": eviction_shock,
        "sharpness_stability": sharpness_stability,
        "revisit_consistency": revisit_consistency,
        "hardware_efficiency": hardware_efficiency,
        "anomalies": {
            "black_frame_indices": black_frames,
            "white_frame_indices": white_frames,
            "freeze_frame_count": len(freeze_frames),
            "has_hard_failure": bool(black_frames or white_frames),
        },
        "series": {
            "laplacian_var": lap_vars,
            "motion_mae": motion_maes,
            "luma_mean": luma_means,
            "saturation_mean": sat_means,
        },
    }


def compute_suite_aggregate(case_results: list[dict[str, Any]], t5_peak_mem_gib: float) -> dict[str, Any]:
    """跨全部 4 条标准用例汇总 4 维核心看板指标。"""
    evict_lap_ratios = [
        c["metrics"]["eviction_shock"]["lap_min_ratio_vs_pre"]
        for c in case_results
        if c["metrics"]["eviction_shock"]["lap_min_ratio_vs_pre"] is not None
    ]
    evict_mot_peaks = [
        c["metrics"]["eviction_shock"]["mot_mae_peak"]
        for c in case_results
        if c["metrics"]["eviction_shock"]["mot_mae_peak"] is not None
    ]
    evict_mot_spikes = [
        c["metrics"]["eviction_shock"]["mot_spike_ratio_vs_pre"]
        for c in case_results
        if c["metrics"]["eviction_shock"]["mot_spike_ratio_vs_pre"] is not None
    ]
    sharp_rets = [c["metrics"]["sharpness_stability"]["sharpness_retention_ratio"] for c in case_results]
    blur_counts = [c["metrics"]["sharpness_stability"]["blur_drop_frame_count"] for c in case_results]

    revisit_items = [
        c["metrics"]["revisit_consistency"]
        for c in case_results
        if c["metrics"]["revisit_consistency"] is not None
    ]
    dit_fps_list = [c["metrics"]["hardware_efficiency"]["dit_steady_fps"] for c in case_results]
    dit_mems = [c["metrics"]["hardware_efficiency"]["dit_peak_mem_gib"] for c in case_results]
    vae_secs = [c["metrics"]["hardware_efficiency"]["vae_elapsed_sec"] for c in case_results]
    vae_mems = [c["metrics"]["hardware_efficiency"]["vae_peak_mem_gib"] for c in case_results]
    hard_failures = sum(1 for c in case_results if c["metrics"]["anomalies"]["has_hard_failure"])

    return {
        "num_cases": len(case_results),
        "hard_failure_cases": hard_failures,
        "dim1_eviction_shock": {
            "lap_min_ratio_vs_pre_mean": round(float(np.mean(evict_lap_ratios)), 4) if evict_lap_ratios else None,
            "lap_min_ratio_vs_pre_worst": round(float(np.min(evict_lap_ratios)), 4) if evict_lap_ratios else None,
            "mot_mae_peak_mean": round(float(np.mean(evict_mot_peaks)), 4) if evict_mot_peaks else None,
            "mot_mae_peak_worst": round(float(np.max(evict_mot_peaks)), 4) if evict_mot_peaks else None,
            "mot_spike_ratio_mean": round(float(np.mean(evict_mot_spikes)), 4) if evict_mot_spikes else None,
        },
        "dim2_sharpness_stability": {
            "sharpness_retention_mean": round(float(np.mean(sharp_rets)), 4) if sharp_rets else None,
            "sharpness_retention_worst": round(float(np.min(sharp_rets)), 4) if sharp_rets else None,
            "total_blur_drop_frames": int(sum(blur_counts)),
        },
        "dim3_revisit_consistency": {
            "num_revisit_cases": len(revisit_items),
            "psnr_best_db_mean": round(float(np.mean([r["psnr_best_db"] for r in revisit_items])), 3)
            if revisit_items
            else None,
            "ssim_best_mean": round(float(np.mean([r["ssim_best"] for r in revisit_items])), 4)
            if revisit_items
            else None,
            "perceptual_revisit_score_mean": round(
                float(np.mean([r["perceptual_revisit_score"] for r in revisit_items])), 4
            )
            if revisit_items
            else None,
            "ms_lowfreq_ssim_mean": round(float(np.mean([r["ms_lowfreq_ssim"] for r in revisit_items])), 4)
            if revisit_items
            else None,
            "shift_tolerant_cos_mean": round(float(np.mean([r["shift_tolerant_cos"] for r in revisit_items])), 4)
            if revisit_items
            else None,
        },
        "dim4_hardware_efficiency": {
            "dit_steady_fps_mean": round(float(np.mean(dit_fps_list)), 3) if dit_fps_list else None,
            "dit_peak_mem_gib_max": round(float(np.max(dit_mems)), 3) if dit_mems else None,
            "vae_elapsed_sec_mean": round(float(np.mean(vae_secs)), 3) if vae_secs else None,
            "vae_peak_mem_gib_max": round(float(np.max(vae_mems)), 3) if vae_mems else None,
            "t5_peak_mem_gib": round(float(t5_peak_mem_gib), 3),
        },
    }


def compute_ab_comparison(
    current_report: dict[str, Any],
    baseline_report: dict[str, Any],
) -> dict[str, Any]:
    """将当前 variant 报告与锁死 baseline 报告按 4 维指标做定量 A/B 对比。"""
    cur_agg = current_report["aggregate"]
    base_agg = baseline_report["aggregate"]

    def _delta(cur_v: float | None, base_v: float | None) -> float | None:
        if cur_v is None or base_v is None:
            return None
        return round(float(cur_v) - float(base_v), 4)

    def _pct(cur_v: float | None, base_v: float | None) -> float | None:
        if cur_v is None or base_v is None or abs(float(base_v)) <= 1e-9:
            return None
        return round((float(cur_v) - float(base_v)) / abs(float(base_v)) * 100.0, 2)

    cur_d1, base_d1 = cur_agg["dim1_eviction_shock"], base_agg["dim1_eviction_shock"]
    cur_d2, base_d2 = cur_agg["dim2_sharpness_stability"], base_agg["dim2_sharpness_stability"]
    cur_d3, base_d3 = cur_agg["dim3_revisit_consistency"], base_agg["dim3_revisit_consistency"]
    cur_d4, base_d4 = cur_agg["dim4_hardware_efficiency"], base_agg["dim4_hardware_efficiency"]

    fps_pct = _pct(cur_d4["dit_steady_fps_mean"], base_d4["dit_steady_fps_mean"])
    mem_delta = _delta(cur_d4["dit_peak_mem_gib_max"], base_d4["dit_peak_mem_gib_max"])
    hard_fail = bool(cur_agg["hard_failure_cases"] > 0)
    hw_regression = bool((fps_pct is not None and fps_pct < -15.0) or (mem_delta is not None and mem_delta > 2.0))

    return {
        "baseline_variant": baseline_report.get("variant", "baseline"),
        "current_variant": current_report.get("variant", "unknown"),
        "deltas": {
            "eviction_lap_min_ratio_mean_delta": _delta(
                cur_d1["lap_min_ratio_vs_pre_mean"], base_d1["lap_min_ratio_vs_pre_mean"]
            ),
            "eviction_mot_peak_mean_delta": _delta(cur_d1["mot_mae_peak_mean"], base_d1["mot_mae_peak_mean"]),
            "sharpness_retention_mean_delta": _delta(
                cur_d2["sharpness_retention_mean"], base_d2["sharpness_retention_mean"]
            ),
            "revisit_psnr_mean_delta_db": _delta(cur_d3["psnr_best_db_mean"], base_d3["psnr_best_db_mean"]),
            "revisit_perceptual_score_delta": _delta(
                cur_d3["perceptual_revisit_score_mean"], base_d3["perceptual_revisit_score_mean"]
            ),
            "dit_steady_fps_pct": fps_pct,
            "dit_peak_mem_gib_delta": mem_delta,
        },
        "gates": {
            "hard_failure_free": not hard_fail,
            "hardware_budget_ok": not hw_regression,
        },
    }
