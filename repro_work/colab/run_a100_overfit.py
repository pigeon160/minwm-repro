#!/usr/bin/env python3
"""Colab A100 (40GB+) 1-Batch Overfit 最小训练闭环验证脚本（Wan2.1-1.3B Action2V）。

设计说明:
- 基于 Stage 1 因果 Teacher-Forcing 真实训练链路：
  CausalWan21Model(use_prope=True, num_frame_per_block=4, local_attn_size=20)
  + Wan21Adapter(causal=True) + FlowMatchingScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
  + FlowMatchingLoss + gradient_checkpointing=True（单卡 A100 40GB 原生可运行，避免 Stage 3 DMD
  四份 1.3B 权重单卡必 OOM）。
- 自动在 Colab 临时盘构造 4-8 条严格符合 CameraLatentLMDBDataset 格式的合成 Latent + 相机轨迹
  LMDB 数据集（经真实 Wan21VAE 编码），关闭权重衰减与随机增强，运行 1-Batch Overfit 验证
  完整前向/反向/PRoPE 梯度流/参数更新闭环无静默 Bug。

硬红线约束:
1. 严禁修改 ./minWM/。
2. 权重与 LMDB 临时数据集必须落在 Colab 临时盘 (/content/checkpoints, /content/overfit_lmdb)，
   严禁写入 Google Drive。
3. 出现 NaN/Inf 或显式硬件/bf16 不支持时立即报错退出，严禁静默降级。
4. 仅同步轻量产物 (loss_curve.json / .csv / 重建样片 .mp4 / 汇总报告) 至 Drive，支持 --auto-unassign。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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


def _download_base_and_sft(
    ckpt_dir: Path, init_from_sft: bool, skip_download: bool
) -> tuple[Path, Path | None]:
    base_dir = ckpt_dir / "Wan2.1-T2V-1.3B"
    sft_ckpt = ckpt_dir / "Wan21/Action2V/stage0_bi_sft/model.pt"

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
        if init_from_sft and not sft_ckpt.exists():
            print(f"[INFO] 正在拉取 MIN-Lab/minWM (Wan21/Action2V/bidirectional) 至临时盘 {ckpt_dir} ...")
            dl_root = ckpt_dir / "_hf_minwm"
            snapshot_download(
                repo_id="MIN-Lab/minWM",
                local_dir=str(dl_root),
                allow_patterns=["Wan21/Action2V/bidirectional/model.pt"],
            )
            src_pt = dl_root / "Wan21/Action2V/bidirectional/model.pt"
            sft_ckpt.parent.mkdir(parents=True, exist_ok=True)
            if sft_ckpt.exists() or sft_ckpt.is_symlink():
                sft_ckpt.unlink()
            sft_ckpt.symlink_to(src_pt.resolve())

    if not (base_dir / "config.json").is_file():
        raise FileNotFoundError(f"基础权重缺失: {base_dir / 'config.json'}")
    return base_dir, (sft_ckpt if (init_from_sft and sft_ckpt.exists()) else None)


def _make_synthetic_video(sample_idx: int, num_pix_frames: int, h: int, w: int) -> torch.Tensor:
    """生成一段含平滑颜色渐变与运动几何块的合成视频 [3, T, H, W]，值域 [-1, 1]。"""
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h), torch.linspace(-1.0, 1.0, w), indexing="ij"
    )
    frames = []
    phase = sample_idx * 1.1
    for t in range(num_pix_frames):
        alpha = t / max(1, num_pix_frames - 1)
        cx = -0.5 + 1.0 * alpha * math.cos(phase)
        cy = -0.3 + 0.6 * alpha * math.sin(phase)
        r = 0.25 * torch.sin(3.0 * xx + phase + alpha * 2.0) + 0.25 * torch.cos(2.0 * yy)
        g = 0.25 * torch.cos(3.0 * yy - phase + alpha * 2.0)
        b = 0.25 * torch.sin(2.0 * (xx + yy) + alpha * 3.0)
        box = ((xx - cx).abs() < 0.22) & ((yy - cy).abs() < 0.22)
        r = torch.where(box, torch.full_like(r, 0.85), r)
        g = torch.where(box, torch.full_like(g, -0.4), g)
        b = torch.where(box, torch.full_like(b, 0.7), b)
        frames.append(torch.stack([r, g, b], dim=0))
    return torch.stack(frames, dim=1).clamp(-1.0, 1.0)  # [3, T, H, W]


def _build_tiny_camera_lmdb(
    lmdb_dir: Path,
    vae,
    num_samples: int,
    num_lat_frames: int,
    height: int,
    width: int,
    device: torch.device,
) -> None:
    """使用真实 Wan21VAE 编码 4-8 条合成视频，写入合法 CameraLatentLMDBDataset LMDB。"""
    import lmdb

    if lmdb_dir.exists():
        shutil.rmtree(lmdb_dir)
    lmdb_dir.mkdir(parents=True, exist_ok=True)

    num_pix_frames = 1 + (num_lat_frames - 1) * 4
    prompts = [
        f"synthetic overfit calibration scene {i}: moving geometric block with smooth camera pan"
        for i in range(num_samples)
    ]

    latents_list = []
    with torch.no_grad():
        for i in range(num_samples):
            vid = _make_synthetic_video(i, num_pix_frames, height, width).to(device=device, dtype=torch.bfloat16)
            lat = vae.encode([vid])[0]  # [16, F, H/8, W/8]
            lat_fchw = lat.permute(1, 0, 2, 3).contiguous().cpu().numpy().astype(np.float16)
            latents_list.append(lat_fchw)

    # 构造合法 OpenCV w2c 相机位姿 poses [N, F, 7] ([tx, ty, tz, qx, qy, qz, qw]) 与 intrinsics [N, 4]
    intrinsics = np.zeros((num_samples, 4), dtype=np.float32)
    intrinsics[:, 0] = 0.9  # fx
    intrinsics[:, 1] = 1.6  # fy
    intrinsics[:, 2] = 0.5  # cx
    intrinsics[:, 3] = 0.5  # cy

    poses = np.zeros((num_samples, num_lat_frames, 7), dtype=np.float32)
    for i in range(num_samples):
        for f in range(num_lat_frames):
            frac = f / max(1, num_lat_frames - 1)
            yaw = 0.35 * frac * (1 if i % 2 == 0 else -1)
            poses[i, f, 0] = 0.2 * frac * math.cos(i)  # tx
            poses[i, f, 1] = 0.0  # ty
            poses[i, f, 2] = -0.3 * frac  # tz
            poses[i, f, 3] = 0.0  # qx
            poses[i, f, 4] = math.sin(yaw * 0.5)  # qy
            poses[i, f, 5] = 0.0  # qz
            poses[i, f, 6] = math.cos(yaw * 0.5)  # qw

    lat_shape = (num_samples,) + latents_list[0].shape
    env = lmdb.open(str(lmdb_dir), map_size=2 * 1024**3)
    with env.begin(write=True) as txn:
        txn.put(b"latents_shape", " ".join(map(str, lat_shape)).encode())
        txn.put(b"intrinsics_shape", " ".join(map(str, intrinsics.shape)).encode())
        txn.put(b"poses_shape", " ".join(map(str, poses.shape)).encode())
        for i in range(num_samples):
            txn.put(f"latents_{i}_data".encode(), latents_list[i].tobytes())
            txn.put(f"prompts_{i}_data".encode(), prompts[i].encode("utf-8"))
            txn.put(f"intrinsics_{i}_data".encode(), intrinsics[i].tobytes())
            txn.put(f"poses_{i}_data".encode(), poses[i].tobytes())
    env.sync()
    env.close()
    print(f"[INFO] 已构建极小 LMDB ({num_samples} 条样本, latents_shape={lat_shape}): {lmdb_dir}")


def _save_decoded_video(vae, latent_fchw: torch.Tensor, out_mp4: Path, fps: int = 16) -> str:
    colab_dir = str(Path(__file__).resolve().parent)
    if colab_dir not in sys.path:
        sys.path.insert(0, colab_dir)
    from video_io import write_video_rgb_uint8

    with torch.no_grad():
        lat_cfhw = latent_fchw.permute(1, 0, 2, 3).contiguous()  # [C, F, H, W]
        vid = vae.decode([lat_cfhw])[0]  # [3, T, H, W] in [-1, 1]
        vid_u8 = (
            ((vid.float().clamp(-1.0, 1.0) + 1.0) * 127.5)
            .round()
            .byte()
            .permute(1, 2, 3, 0)
            .cpu()
            .numpy()
        )
    backend = write_video_rgb_uint8(vid_u8, out_mp4, fps=fps)
    print(f"[INFO] 写出重建视频 ({backend}): {out_mp4}", flush=True)
    return backend


def _compute_grad_norms(model: torch.nn.Module) -> tuple[float, float]:
    total_sq = 0.0
    prope_sq = 0.0
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        if not torch.isfinite(p.grad).all():
            raise RuntimeError(f"[ERROR] 参数 {name} 梯度出现 NaN/Inf！")
        sq = float(p.grad.detach().float().pow(2).sum().item())
        total_sq += sq
        if "prope_o" in name:
            prope_sq += sq
    return math.sqrt(total_sq), math.sqrt(prope_sq)


def _sync_lightweight_outputs(local_out: Path, drive_out: Path | None) -> None:
    if drive_out is None:
        return
    dst = drive_out / "a100_overfit"
    dst.mkdir(parents=True, exist_ok=True)
    for item in local_out.iterdir():
        if item.is_file() and item.suffix in {".mp4", ".json", ".csv", ".log", ".txt"}:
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
    p = argparse.ArgumentParser(description="Wan2.1-1.3B Colab A100 1-Batch Overfit 最小训练闭环")
    p.add_argument("--minwm-dir", type=Path, default=Path("/content/minwm_workspace/minWM"))
    p.add_argument("--ckpt-dir", type=Path, default=Path("/content/checkpoints"))
    p.add_argument("--lmdb-dir", type=Path, default=Path("/content/overfit_lmdb"))
    p.add_argument("--output-dir", type=Path, default=Path("/content/repro_outputs/a100_overfit"))
    p.add_argument("--drive-out", type=Path, default=None, help="Google Drive 轻量产物目录")
    p.add_argument("--num-samples", type=int, default=4, help="极小样本数量（建议 4-8）")
    p.add_argument("--steps", type=int, default=150, help="Overfit 训练步数（建议 100-300）")
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num-frames", type=int, default=12, help="Latent 帧数（须为 4 的倍数，如 12 或 20）")
    p.add_argument("--height", type=int, default=256, help="像素高（须为 16 的倍数；默认 256 加速 overfit，或设 480 对齐全分辨率）")
    p.add_argument("--width", type=int, default=448, help="像素宽（须为 16 的倍数；默认 448 加速 overfit，或设 832 对齐全分辨率）")
    p.add_argument("--init-from-sft", action="store_true", help="是否加载 stage0_bi_sft 权重作为起点")
    p.add_argument("--fixed-noise", action="store_true", help="固定噪声与时间步，观察纯优化收敛曲线")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--auto-unassign", action="store_true")
    return p.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)

    args = parse_args()
    exit_code = 0
    try:
        _assert_not_drive_path(args.ckpt_dir, "--ckpt-dir")
        _assert_not_drive_path(args.lmdb_dir, "--lmdb-dir")
        _ensure_minwm_on_path(args.minwm_dir)

        if not torch.cuda.is_available():
            raise RuntimeError("[ERROR] 未检测到 CUDA GPU，拒绝静默回退至 CPU！")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("[ERROR] 当前 GPU 不支持 bfloat16，拒绝静默降级至 fp32！")
        if args.num_frames % 4 != 0:
            raise ValueError(f"--num-frames ({args.num_frames}) 必须为 num_frame_per_block=4 的整数倍！")

        torch.manual_seed(args.seed)
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        args.output_dir.mkdir(parents=True, exist_ok=True)

        from minwm.data.datasets.lmdb import CameraLatentLMDBDataset
        from minwm.engine.checkpoint import load_model_weights
        from minwm.engine.training.losses import FlowMatchingLoss
        from minwm.modeling.wan21.adapter import Wan21Adapter
        from minwm.modeling.wan21.causal import CausalWan21Model
        from minwm.modeling.wan21.layers.attention import (
            FLASH_ATTN_2_AVAILABLE,
            FLASH_ATTN_3_AVAILABLE,
        )
        from minwm.modeling.wan21.vae import Wan21VAE
        from minwm.sampling.schedulers import FlowMatchingScheduler

        active_backend = (
            "flash_attn_3"
            if FLASH_ATTN_3_AVAILABLE
            else ("flash_attn_2" if FLASH_ATTN_2_AVAILABLE else "sdpa_fallback")
        )
        print(f"[INFO] GPU={gpu_name} | active_attention_backend={active_backend}")

        base_dir, sft_ckpt = _download_base_and_sft(args.ckpt_dir, args.init_from_sft, args.skip_download)

        # 1. 构建极小 LMDB 数据集（仅 4-8 条样本，经真实 Wan21VAE 编码）
        vae = Wan21VAE(
            vae_pth=str(base_dir / "Wan2.1_VAE.pth"),
            dtype=torch.bfloat16,
            device=str(device),
        )
        _build_tiny_camera_lmdb(
            args.lmdb_dir,
            vae=vae,
            num_samples=args.num_samples,
            num_lat_frames=args.num_frames,
            height=args.height,
            width=args.width,
            device=device,
        )
        dataset = CameraLatentLMDBDataset(str(args.lmdb_dir))
        # 保存第 0 条样本的 GT 参考视频，方便与重建样片对比
        gt_item = dataset[0]
        _save_decoded_video(
            vae, gt_item["clean_latent"].to(device=device, dtype=torch.bfloat16), args.output_dir / "gt_sample0.mp4"
        )
        # 暂时把 VAE 移回 CPU 腾出显存给 1.3B 训练
        vae.model.to("cpu")
        torch.cuda.empty_cache()

        # 2. 构建真实 Wan2.1-1.3B CausalWan21Model (use_prope=True, activation_checkpointing=True)
        model = CausalWan21Model.from_pretrained(
            str(base_dir),
            use_prope=True,
            num_frame_per_block=4,
            local_attn_size=20,
            low_cpu_mem_usage=False,
        )
        if sft_ckpt is not None:
            print(f"[INFO] 加载 stage0_bi_sft 初始权重: {sft_ckpt}")
            load_model_weights(model, str(sft_ckpt), key="auto", prefer_ema=False, strict=False)
        else:
            # 若仅从 Base T2V 启动，给 prope_o 一个极小非零扰动或保持原生零初始化均可（零初始化时 prope_o.weight 梯度依然非零）
            print("[INFO] 使用 Wan2.1-T2V-1.3B Base 权重初始化（prope_o 遵循上游零初始化）。")

        model.gradient_checkpointing = True
        model = model.to(device=device, dtype=torch.bfloat16).train()

        adapter = Wan21Adapter(causal=True, text_len=512, text_dim=4096, dtype="bfloat16")
        scheduler = FlowMatchingScheduler(
            num_train_timesteps=1000,
            shift=5.0,
            sigma_min=0.0,
            extra_one_step=True,
        )
        loss_fn = FlowMatchingLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)

        # 3. 1-Batch Overfit 主循环（关闭增强与冗余正则化）
        fixed_gen = torch.Generator(device=device).manual_seed(args.seed + 100)
        fixed_noise = None
        fixed_timestep = None

        history: list[dict[str, Any]] = []
        torch.cuda.reset_peak_memory_stats()

        def _make_batch(idx: int) -> dict[str, Any]:
            nonlocal fixed_noise, fixed_timestep
            item = dataset[idx % len(dataset)]
            clean = item["clean_latent"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)  # [1, F, C, H, W]
            viewmats = item["viewmats"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            Ks = item["Ks"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            B, F, C, H, W = clean.shape
            num_blocks = F // 4

            if args.fixed_noise and fixed_noise is not None:
                noise = fixed_noise
                timestep = fixed_timestep
            else:
                noise = torch.randn(clean.shape, device=device, dtype=torch.bfloat16, generator=fixed_gen)
                # 块级共享时间步（对齐 stage1_ar_tf FlowNoise）
                blk_idx = torch.randint(
                    100, 900, (B, num_blocks), device=device, generator=fixed_gen
                )
                ts_table = scheduler.timesteps.to(device)
                blk_t = ts_table[blk_idx]  # [B, num_blocks]
                timestep = blk_t.repeat_interleave(4, dim=1)  # [B, F]
                if args.fixed_noise:
                    fixed_noise = noise
                    fixed_timestep = timestep

            noisy = scheduler.add_noise(
                clean.flatten(0, 1), noise.flatten(0, 1), timestep.flatten(0, 1)
            ).unflatten(0, (B, F))
            target = noise - clean
            context = adapter.encode_text(None, B, device)  # 零文本条件，聚焦 DiT + PRoPE 闭环
            return {
                "clean": clean,
                "noisy": noisy,
                "timestep": timestep,
                "target": target,
                "context": context,
                "viewmats": viewmats,
                "Ks": Ks,
            }

        for step in range(args.steps):
            t0 = time.perf_counter()
            batch = _make_batch(0 if args.fixed_noise else step)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                pred = adapter.denoise(
                    model,
                    noisy=batch["noisy"],
                    timestep=batch["timestep"],
                    context=batch["context"],
                    clean=batch["clean"],
                    viewmats=batch["viewmats"],
                    Ks=batch["Ks"],
                )
                loss = loss_fn(pred, batch, scheduler)

            if not torch.isfinite(loss):
                raise RuntimeError(f"[ERROR] Step {step} 出现非有限 Loss: {loss.item()}！")

            loss.backward()
            total_gn, prope_gn = _compute_grad_norms(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            torch.cuda.synchronize()
            step_ms = (time.perf_counter() - t0) * 1000.0

            rec = {
                "step": step,
                "loss": float(loss.item()),
                "total_grad_norm": total_gn,
                "prope_o_grad_norm": prope_gn,
                "step_ms": round(step_ms, 2),
                "peak_mem_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
            }
            history.append(rec)

            if step % args.log_interval == 0 or step == args.steps - 1:
                print(
                    f"[Step {step:04d}/{args.steps}] loss={rec['loss']:.6f} | "
                    f"grad_norm={total_gn:.4f} | prope_o_gn={prope_gn:.4f} | "
                    f"step_ms={rec['step_ms']:.1f} | peak_mem={rec['peak_mem_gb']:.2f}GB"
                )

            # 在首步和末步导出一步去噪重建样本（x0_pred）供肉眼比对
            if step in (0, args.steps - 1):
                with torch.no_grad():
                    x0_pred = scheduler.predict_x0(batch["noisy"], pred.detach(), batch["timestep"])[0]
                vae.model.to(device)
                _save_decoded_video(
                    vae, x0_pred.to(dtype=torch.bfloat16), args.output_dir / f"recon_step{step:04d}.mp4"
                )
                vae.model.to("cpu")
                torch.cuda.empty_cache()

        init_loss = history[0]["loss"]
        final_avg_loss = float(np.mean([r["loss"] for r in history[-min(10, len(history)) :]]))
        converged = final_avg_loss < init_loss * 0.5

        # 导出 Loss 曲线（JSON + CSV）
        summary = {
            "gpu_name": gpu_name,
            "active_attention_backend": active_backend,
            "num_samples": args.num_samples,
            "steps": args.steps,
            "lr": args.lr,
            "fixed_noise": args.fixed_noise,
            "resolution": [args.height, args.width],
            "num_lat_frames": args.num_frames,
            "init_loss": init_loss,
            "final_avg_loss": final_avg_loss,
            "loss_drop_ratio": round(final_avg_loss / max(init_loss, 1e-12), 4),
            "converged": converged,
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
            "history": history,
        }
        with open(args.output_dir / "loss_curve.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        with open(args.output_dir / "loss_curve.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

        print(
            f"[SUMMARY] init_loss={init_loss:.6f} -> final_avg_loss={final_avg_loss:.6f} "
            f"(ratio={summary['loss_drop_ratio']}) | converged={converged}"
        )
        if not converged:
            print("[WARN] 末段平均 Loss 未降至初始 Loss 的 50% 以下，请检查学习率或步数。", file=sys.stderr)
    finally:
        if args.output_dir.exists():
            _sync_lightweight_outputs(args.output_dir, args.drive_out)
        _maybe_unassign(args.auto_unassign)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
