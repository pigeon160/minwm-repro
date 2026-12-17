#!/usr/bin/env python3
"""Colab L4 (24GB) 4 步交互推理最小 Sanity 验证脚本（Wan2.1-1.3B Action2V）。

硬红线约束:
1. 严禁修改 ./minWM/，仅通过只读路径导入并调用上游 BaseInferencer。
2. 权重必须下载到 Colab 临时盘 (/content/checkpoints)，严禁指向 Google Drive。
3. 显式启用 DMD EMA 权重 (prefer_ema=True / aux/generator_ema)，并统一处理
   stage2_ar_ode (config) vs stage2a_ar_ode (README) 路径约定。
4. 显式检测并记录注意力后端 (FA3/FA2/SDPA) 与 bf16 能力，出现 NaN/Inf、
   全黑帧或帧率/尺寸异常时明确报错，严禁静默降级。
5. 仅同步轻量产物 (.mp4 / .json / 日志) 至 Google Drive，支持 --auto-unassign。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _assert_not_drive_path(path: Path, label: str) -> None:
    s = str(path.resolve())
    if "/drive/" in s or "/MyDrive/" in s or "/Shareddrives/" in s:
        raise ValueError(f"[ERROR] 违反 Colab 铁律：{label} ({s}) 严禁指向 Google Drive！")


def _ensure_minwm_on_path(minwm_dir: Path) -> None:
    if not (minwm_dir / "minwm").is_dir():
        raise FileNotFoundError(f"未找到上游 minWM 包目录: {minwm_dir}")
    if str(minwm_dir) not in sys.path:
        sys.path.insert(0, str(minwm_dir))


def _download_checkpoints(ckpt_dir: Path, stage: str, skip_download: bool) -> tuple[Path, Path]:
    """拉取 Wan2.1-T2V-1.3B 基础权重与对应阶段 Action2V 权重至临时盘。"""
    base_dir = ckpt_dir / "Wan2.1-T2V-1.3B"

    # 统一处理 Phase 1 核查出的路径差异：
    # config 统一使用 stage2_ar_ode/model.pt，而上游 README 文档写 stage2a_ar_ode/
    stage_map = {
        "stage3_ar_dmd": ("Wan21/Action2V/dmd", ckpt_dir / "Wan21/Action2V/stage3_ar_dmd"),
        "stage2_ar_ode": ("Wan21/Action2V/causal_ode", ckpt_dir / "Wan21/Action2V/stage2_ar_ode"),
        "stage2_ar_cd": ("Wan21/Action2V/causal_cd", ckpt_dir / "Wan21/Action2V/stage2_ar_cd"),
    }
    if stage not in stage_map:
        raise ValueError(f"不支持的 stage: {stage}，可选: {list(stage_map.keys())}")

    hf_subdir, local_stage_dir = stage_map[stage]
    stage_ckpt = local_stage_dir / "model.pt"

    if not skip_download:
        from huggingface_hub import snapshot_download

        if not (base_dir / "config.json").is_file():
            print(f"[INFO] 正在拉取 Wan-AI/Wan2.1-T2V-1.3B 至临时盘 {base_dir} ...")
            snapshot_download(
                repo_id="Wan-AI/Wan2.1-T2V-1.3B",
                local_dir=str(base_dir),
                allow_patterns=[
                    "config.json",
                    "diffusion_pytorch_model.safetensors",
                    "Wan2.1_VAE.pth",
                    "models_t5_umt5-xxl-enc-bf16.pth",
                    "google/umt5-xxl/*",
                ],
            )
        else:
            print(f"[INFO] 已存在基础权重: {base_dir}")

        if not stage_ckpt.is_file():
            print(f"[INFO] 正在拉取 MIN-Lab/minWM ({hf_subdir}) 至临时盘 {ckpt_dir} ...")
            dl_root = ckpt_dir / "_hf_minwm"
            snapshot_download(
                repo_id="MIN-Lab/minWM",
                local_dir=str(dl_root),
                allow_patterns=[f"{hf_subdir}/*"],
            )
            src_dir = dl_root / hf_subdir
            local_stage_dir.mkdir(parents=True, exist_ok=True)
            src_pt = src_dir / "model.pt"
            if not src_pt.is_file():
                pts = sorted(src_dir.glob("*.pt"))
                if not pts:
                    raise FileNotFoundError(f"下载目录中未找到 .pt 权重: {src_dir}")
                src_pt = pts[0]
            if stage_ckpt.exists() or stage_ckpt.is_symlink():
                stage_ckpt.unlink()
            stage_ckpt.symlink_to(src_pt.resolve())
            # 同步兼容 README 中的 stage2a_ar_ode 命名，创建只读软链
            if stage == "stage2_ar_ode":
                alias_dir = ckpt_dir / "Wan21/Action2V/stage2a_ar_ode"
                alias_dir.mkdir(parents=True, exist_ok=True)
                alias_pt = alias_dir / "model.pt"
                if alias_pt.exists() or alias_pt.is_symlink():
                    alias_pt.unlink()
                alias_pt.symlink_to(src_pt.resolve())
        else:
            print(f"[INFO] 已存在阶段权重: {stage_ckpt}")

    if not (base_dir / "config.json").is_file():
        raise FileNotFoundError(f"基础权重缺失: {base_dir / 'config.json'}")
    if not stage_ckpt.exists():
        raise FileNotFoundError(f"阶段权重缺失: {stage_ckpt}")
    return base_dir, stage_ckpt


def _inspect_checkpoint_ema_status(ckpt_path: Path) -> dict[str, Any]:
    """轻探权重顶层 key，确认是否包含 EMA 权重（如 generator_ema / aux/generator_ema）。"""
    info: dict[str, Any] = {"path": str(ckpt_path), "is_dir": ckpt_path.is_dir(), "top_keys": []}
    if ckpt_path.is_file():
        obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            keys = list(obj.keys())
            info["top_keys"] = keys[:20]
            info["has_ema_key"] = any("ema" in str(k).lower() for k in keys)
            info["has_aux_generator_ema"] = (
                "aux/generator_ema" in keys
                or (isinstance(obj.get("aux"), dict) and "generator_ema" in obj["aux"])
                or "generator_ema" in keys
            )
    return info


def _validate_video_and_latent(
    mp4_path: Path,
    latent_path: Path | None,
    expected_fps: int,
    expected_frames: int,
) -> dict[str, Any]:
    """自动校验生成视频的帧率、帧数、分辨率、色彩范围、全黑帧与 Latent NaN/Inf。"""
    import imageio.v2 as imageio

    if not mp4_path.is_file():
        raise FileNotFoundError(f"推理未生成预期视频文件: {mp4_path}")

    reader = imageio.get_reader(str(mp4_path))
    meta = reader.get_meta_data()
    fps = float(meta.get("fps", 0.0))
    frames = [np.asarray(f) for f in reader]
    reader.close()

    if not frames:
        raise RuntimeError(f"视频为空（0 帧）: {mp4_path}")

    arr = np.stack(frames, axis=0)  # [T, H, W, 3], uint8
    t_cnt, h_px, w_px = arr.shape[:3]
    arr_f = arr.astype(np.float32)

    has_nan_pix = bool(not np.isfinite(arr_f).all())
    frame_means = arr_f.mean(axis=(1, 2, 3))
    frame_maxs = arr_f.max(axis=(1, 2, 3))
    black_frames = [int(i) for i in range(t_cnt) if frame_means[i] < 1.0 and frame_maxs[i] < 5.0]
    white_frames = [int(i) for i in range(t_cnt) if frame_means[i] > 254.0]
    temporal_diff = float(np.abs(np.diff(arr_f, axis=0)).mean()) if t_cnt > 1 else 0.0

    latent_check: dict[str, Any] = {"present": False}
    if latent_path is not None and latent_path.is_file():
        lat = torch.load(str(latent_path), map_location="cpu", weights_only=False)
        if isinstance(lat, dict):
            lat_tensor = next((v for v in lat.values() if isinstance(v, torch.Tensor)), None)
        elif isinstance(lat, torch.Tensor):
            lat_tensor = lat
        else:
            lat_tensor = None
        if lat_tensor is not None:
            lat_f = lat_tensor.float()
            latent_check = {
                "present": True,
                "shape": list(lat_tensor.shape),
                "dtype": str(lat_tensor.dtype),
                "finite": bool(torch.isfinite(lat_f).all().item()),
                "min": float(lat_f.min().item()),
                "max": float(lat_f.max().item()),
                "std": float(lat_f.std().item()),
            }

    issues = []
    if abs(fps - expected_fps) > 1.0:
        issues.append(f"FPS 异常: got {fps}, expected ~{expected_fps}")
    if t_cnt != expected_frames:
        issues.append(f"总帧数异常: got {t_cnt}, expected {expected_frames}")
    if has_nan_pix:
        issues.append("像素帧包含 NaN/Inf")
    if black_frames:
        issues.append(f"检测到全黑帧索引: {black_frames}")
    if white_frames:
        issues.append(f"检测到全白过曝帧索引: {white_frames}")
    if temporal_diff < 1e-3:
        issues.append(f"视频疑似完全静止（temporal_diff={temporal_diff:.6f}）")
    if latent_check.get("present") and not latent_check.get("finite", True):
        issues.append("Latent 张量包含 NaN/Inf")

    return {
        "mp4": str(mp4_path),
        "num_frames": int(t_cnt),
        "resolution": [int(h_px), int(w_px)],
        "fps": fps,
        "pixel_min": float(arr_f.min()),
        "pixel_max": float(arr_f.max()),
        "pixel_mean": float(arr_f.mean()),
        "pixel_std": float(arr_f.std()),
        "temporal_diff_mean": temporal_diff,
        "black_frame_indices": black_frames,
        "white_frame_indices": white_frames,
        "latent_check": latent_check,
        "passed": len(issues) == 0,
        "issues": issues,
    }


def _sync_lightweight_outputs(local_out: Path, drive_out: Path | None) -> None:
    if drive_out is None:
        return
    dst = drive_out / "l4_sanity"
    dst.mkdir(parents=True, exist_ok=True)
    for item in local_out.iterdir():
        # 仅同步轻量产出：.mp4, .json, .log（排除大体积权重或中间缓存）
        if item.is_file() and item.suffix in {".mp4", ".json", ".log", ".txt"}:
            shutil.copy2(item, dst / item.name)
    print(f"[INFO] 已同步轻量产物至 Google Drive: {dst}")


def _maybe_unassign(enabled: bool) -> None:
    if not enabled:
        return
    print("[INFO] --auto-unassign 已启用，正在释放 Colab GPU 实例...")
    try:
        from google.colab import runtime  # type: ignore

        runtime.unassign()
    except Exception as exc:
        print(f"[WARN] runtime.unassign() 调用失败（可能不在 Colab 环境中）: {exc}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wan2.1-1.3B Colab L4 4 步交互推理 Sanity 验证")
    p.add_argument("--minwm-dir", type=Path, default=Path("/content/minwm_workspace/minWM"))
    p.add_argument("--ckpt-dir", type=Path, default=Path("/content/checkpoints"))
    p.add_argument("--output-dir", type=Path, default=Path("/content/repro_outputs/l4_sanity"))
    p.add_argument("--drive-out", type=Path, default=None, help="Google Drive 轻量产物目录")
    p.add_argument(
        "--stage",
        type=str,
        default="stage3_ar_dmd",
        choices=["stage3_ar_dmd", "stage2_ar_ode", "stage2_ar_cd"],
    )
    p.add_argument("--num-samples", type=int, default=2, help="从官方 example_t2v.json 取前 N 条样本")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--auto-unassign", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    exit_code = 0
    try:
        _assert_not_drive_path(args.ckpt_dir, "--ckpt-dir")
        _ensure_minwm_on_path(args.minwm_dir)

        if not torch.cuda.is_available():
            raise RuntimeError("[ERROR] 未检测到 CUDA GPU，拒绝静默回退至 CPU！")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("[ERROR] 当前 GPU 不支持 bfloat16，拒绝静默降级至 fp32！")

        from minwm.config import apply_overrides, load
        from minwm.engine import BaseInferencer
        from minwm.modeling.wan21.layers.attention import (
            FLASH_ATTN_2_AVAILABLE,
            FLASH_ATTN_3_AVAILABLE,
        )

        active_backend = (
            "flash_attn_3"
            if FLASH_ATTN_3_AVAILABLE
            else ("flash_attn_2" if FLASH_ATTN_2_AVAILABLE else "sdpa_fallback")
        )
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[INFO] GPU={gpu_name} | active_attention_backend={active_backend}")
        if active_backend == "sdpa_fallback":
            print("[WARN] 当前无 flash-attn 预编译包，已显式回退至 PyTorch 原生 SDPA。")

        base_dir, stage_ckpt = _download_checkpoints(args.ckpt_dir, args.stage, args.skip_download)
        ema_probe = _inspect_checkpoint_ema_status(stage_ckpt)
        print(f"[INFO] Checkpoint 探针: {json.dumps(ema_probe, ensure_ascii=False)}")

        args.output_dir.mkdir(parents=True, exist_ok=True)

        # 从上游只读 assets/example_t2v.json 抽取前 N 条官方 Prompt + 标准轨迹
        src_bench = args.minwm_dir / "assets/example_t2v.json"
        with open(src_bench, "r", encoding="utf-8") as f:
            bench_items = json.load(f)[: max(1, args.num_samples)]
        local_bench = args.output_dir / "sanity_benchmark.json"
        with open(local_bench, "w", encoding="utf-8") as f:
            json.dump(bench_items, f, indent=2, ensure_ascii=False)

        cfg_path = args.minwm_dir / f"configs/wan21/action2v/infer/{args.stage}.py"
        overrides = [
            f"model._from_pretrained={base_dir}",
            f"text_encoder.checkpoint_path={base_dir}/models_t5_umt5-xxl-enc-bf16.pth",
            f"text_encoder.tokenizer_path={base_dir}/google/umt5-xxl/",
            f"vae.vae_pth={base_dir}/Wan2.1_VAE.pth",
            f"inference.checkpoint={stage_ckpt}",
            f"inference.benchmark={local_bench}",
            f"inference.output_dir={args.output_dir}",
            f"inference.seed={args.seed}",
            "inference.sp_size=1",
            "inference.dtype=bfloat16",
            # 显式启用 DMD EMA 权重（对 stage3_ar_dmd 优先读取 EMA / aux/generator_ema）
            f"inference.prefer_ema={'True' if args.stage == 'stage3_ar_dmd' else 'False'}",
        ]

        cfg = apply_overrides(load(str(cfg_path)), overrides)

        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        inferencer = BaseInferencer(cfg)
        inferencer.run()
        elapsed = time.perf_counter() - t0
        peak_mem_gb = torch.cuda.max_memory_allocated() / (1024**3)

        expected_fps = int(cfg["inference"].get("fps", 16))
        num_lat_frames = int(cfg["inference"].get("num_frames", 20))
        expected_pix_frames = 1 + (num_lat_frames - 1) * 4

        sample_reports = []
        all_passed = True
        for item in bench_items:
            sid = item["id"]
            mp4_path = args.output_dir / f"{sid}.mp4"
            lat_path = args.output_dir / f"{sid}.latents.pt"
            rep = _validate_video_and_latent(mp4_path, lat_path, expected_fps, expected_pix_frames)
            rep["id"] = sid
            rep["trajectory"] = item.get("trajectory")
            sample_reports.append(rep)
            if not rep["passed"]:
                all_passed = False

        report = {
            "stage": args.stage,
            "gpu_name": gpu_name,
            "active_attention_backend": active_backend,
            "prefer_ema": args.stage == "stage3_ar_dmd",
            "checkpoint_probe": ema_probe,
            "seed": args.seed,
            "num_samples": len(bench_items),
            "total_elapsed_sec": round(elapsed, 2),
            "peak_gpu_memory_gb": round(peak_mem_gb, 2),
            "all_passed": all_passed,
            "samples": sample_reports,
        }
        report_path = args.output_dir / "sanity_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print(json.dumps(report, indent=2, ensure_ascii=False))
        if not all_passed:
            print("[ERROR] Sanity 校验未全部通过，请检查 sanity_report.json 中的 issues！", file=sys.stderr)
            exit_code = 1
    finally:
        if args.output_dir.exists():
            _sync_lightweight_outputs(args.output_dir, args.drive_out)
        _maybe_unassign(args.auto_unassign)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
