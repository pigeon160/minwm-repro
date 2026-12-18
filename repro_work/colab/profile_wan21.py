#!/usr/bin/env python3
"""硬件级推理与训练 Profiling 脚本（Wan2.1-1.3B Action2V）。

硬红线约束:
1. 严禁修改 ./minWM/，仅通过只读路径导入并挂接 forward_hook / CUDA Event 探针。
2. 权重仅允许落盘 Colab 临时盘 (/content/checkpoints)，严禁写入 Google Drive。
3. 严禁源码编译 flash-attn；显式探测并记录当前注意力后端 (FA3 / FA2 / sdpa_fallback)。
4. 仅导出轻量 profile_report.json 与 profile_summary.md（严禁写出几十 MB Chrome trace），
   同步至 --drive-out 时避免同名子目录双层嵌套，支持 --auto-unassign。
5. 支持 --dry-run-cpu：在无 GPU 环境下基于 ./minWM/ 真实 CausalWan21Model 缩微配置跑通
   全部 hook 注册、计时聚合、JSON 与 Markdown 导出。
"""

from __future__ import annotations

import torch
import argparse
import gc
import json
import math
import shutil
import sys
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 基础护栏与路径辅助
# ---------------------------------------------------------------------------


def _assert_not_drive_path(path: Path, label: str) -> None:
    s = str(path.resolve())
    if "/drive/" in s or "/MyDrive/" in s or "/Shareddrives/" in s:
        raise ValueError(f"[ERROR] 违反 Colab 铁律：{label} ({s}) 严禁指向 Google Drive！")


def _ensure_minwm_on_path(minwm_dir: Path) -> None:
    if not (minwm_dir / "minwm").is_dir():
        raise FileNotFoundError(f"未找到上游 minWM 包目录: {minwm_dir}")
    if str(minwm_dir) not in sys.path:
        sys.path.insert(0, str(minwm_dir))


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _detect_env_info(device: torch.device, minwm_dir: Path) -> dict[str, Any]:
    from minwm.modeling.wan21.layers.attention import (
        FLASH_ATTN_2_AVAILABLE,
        FLASH_ATTN_3_AVAILABLE,
    )

    if device.type == "cuda":
        if FLASH_ATTN_3_AVAILABLE:
            backend = "flash_attn_3"
        elif FLASH_ATTN_2_AVAILABLE:
            backend = "flash_attn_2"
        else:
            backend = "sdpa_fallback"
        props = torch.cuda.get_device_properties(device)
        gpu_name = props.name
        gpu_mem_gib = round(props.total_memory / (1024**3), 2)
        gpu_cap = [int(props.major), int(props.minor)]
    else:
        backend = "cpu_sdpa_dry_run"
        gpu_name = "CPU (dry-run)"
        gpu_mem_gib = 0.0
        gpu_cap = []

    try:
        from torch.nn.attention.flex_attention import flex_attention  # noqa: F401

        flex_ok = True
    except Exception:
        flex_ok = False

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "gpu_name": gpu_name,
        "gpu_memory_gib": gpu_mem_gib,
        "gpu_capability": gpu_cap,
        "flash_attn_2_available": bool(FLASH_ATTN_2_AVAILABLE),
        "flash_attn_3_available": bool(FLASH_ATTN_3_AVAILABLE),
        "flex_attention_available": flex_ok,
        "active_attention_backend": backend,
        "minwm_dir": str(minwm_dir.resolve()),
    }


def _download_checkpoints(ckpt_dir: Path, skip_download: bool) -> tuple[Path, Path]:
    """拉取 Wan2.1-T2V-1.3B 基础权重与 stage3_ar_dmd 权重至临时盘。"""
    base_dir = ckpt_dir / "Wan2.1-T2V-1.3B"
    stage_dir = ckpt_dir / "Wan21/Action2V/stage3_ar_dmd"
    stage_ckpt = stage_dir / "model.pt"

    if not skip_download:
        from huggingface_hub import snapshot_download

        if not (base_dir / "config.json").is_file():
            print(f"[INFO] 正在拉取 Wan-AI/Wan2.1-T2V-1.3B 至临时盘 {base_dir} ...", flush=True)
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
        if not stage_ckpt.is_file():
            print(f"[INFO] 正在拉取 MIN-Lab/minWM (Wan21/Action2V/dmd) 至临时盘 {ckpt_dir} ...", flush=True)
            dl_root = ckpt_dir / "_hf_minwm"
            snapshot_download(
                repo_id="MIN-Lab/minWM",
                local_dir=str(dl_root),
                allow_patterns=["Wan21/Action2V/dmd/*"],
            )
            src_dir = dl_root / "Wan21/Action2V/dmd"
            stage_dir.mkdir(parents=True, exist_ok=True)
            src_pt = src_dir / "model.pt"
            if not src_pt.is_file():
                pts = sorted(src_dir.glob("*.pt"))
                if not pts:
                    raise FileNotFoundError(f"下载目录中未找到 .pt 权重: {src_dir}")
                src_pt = pts[0]
            if stage_ckpt.exists() or stage_ckpt.is_symlink():
                stage_ckpt.unlink()
            stage_ckpt.symlink_to(src_pt.resolve())

    if not (base_dir / "config.json").is_file():
        raise FileNotFoundError(f"基础权重缺失: {base_dir / 'config.json'}")
    if not stage_ckpt.exists():
        raise FileNotFoundError(f"阶段权重缺失: {stage_ckpt}")
    return base_dir, stage_ckpt


# ---------------------------------------------------------------------------
# CUDA Event / CPU 计时器与 DiT 30 层模块 Hook 探针
# ---------------------------------------------------------------------------


class _EventTimer:
    """GPU 使用 torch.cuda.Event(enable_timing=True)，CPU 使用 perf_counter。"""

    def __init__(self, device: torch.device) -> None:
        self.use_cuda = device.type == "cuda"
        self.elapsed_ms: float = 0.0
        self._t0: float = 0.0
        self._ev_start = None
        self._ev_end = None

    def __enter__(self) -> "_EventTimer":
        if self.use_cuda:
            self._ev_start = torch.cuda.Event(enable_timing=True)
            self._ev_end = torch.cuda.Event(enable_timing=True)
            self._ev_start.record()
        else:
            self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.use_cuda:
            self._ev_end.record()
            torch.cuda.synchronize()
            self.elapsed_ms = float(self._ev_start.elapsed_time(self._ev_end))
        else:
            self.elapsed_ms = (time.perf_counter() - self._t0) * 1000.0


class DiTBlockHookProfiler:
    """对 CausalWan21Model.blocks[*] 的 self_attn / cross_attn / ffn 注册 forward hook。

    GPU 模式下每对 pre/post hook 记录一对 CUDA Event，在 synchronize() 后一次性结算耗时，
    避免每层同步破坏流水线。
    """

    CATEGORIES = ("self_attn", "cross_attn", "ffn")

    def __init__(self, model: nn.Module, device: torch.device) -> None:
        self.model = model
        self.use_cuda = device.type == "cuda"
        self._handles: list[Any] = []
        self._pending_cuda: dict[str, list[tuple[Any, Any]]] = {c: [] for c in self.CATEGORIES}
        self._cpu_ms: dict[str, float] = {c: 0.0 for c in self.CATEGORIES}
        self._counts: dict[str, int] = {c: 0 for c in self.CATEGORIES}
        self._active_stack: dict[int, Any] = {}
        self.enabled: bool = False

    def attach(self) -> None:
        blocks = getattr(self.model, "blocks", [])
        for blk in blocks:
            for cat in self.CATEGORIES:
                sub = getattr(blk, cat, None)
                if sub is None:
                    continue
                key = id(sub)

                def _pre_hook(_mod, _inp, _cat=cat, _key=key):
                    if not self.enabled:
                        return
                    if self.use_cuda:
                        ev = torch.cuda.Event(enable_timing=True)
                        ev.record()
                        self._active_stack[_key] = ev
                    else:
                        self._active_stack[_key] = time.perf_counter()

                def _post_hook(_mod, _inp, _out, _cat=cat, _key=key):
                    if not self.enabled or _key not in self._active_stack:
                        return
                    start_tok = self._active_stack.pop(_key)
                    self._counts[_cat] += 1
                    if self.use_cuda:
                        ev_end = torch.cuda.Event(enable_timing=True)
                        ev_end.record()
                        self._pending_cuda[_cat].append((start_tok, ev_end))
                    else:
                        self._cpu_ms[_cat] += (time.perf_counter() - start_tok) * 1000.0

                self._handles.append(sub.register_forward_pre_hook(_pre_hook))
                self._handles.append(sub.register_forward_hook(_post_hook))

    def reset(self) -> None:
        self._pending_cuda = {c: [] for c in self.CATEGORIES}
        self._cpu_ms = {c: 0.0 for c in self.CATEGORIES}
        self._counts = {c: 0 for c in self.CATEGORIES}
        self._active_stack.clear()

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._active_stack.clear()

    def summarize(self) -> dict[str, Any]:
        totals_ms: dict[str, float] = {}
        if self.use_cuda:
            torch.cuda.synchronize()
            for cat in self.CATEGORIES:
                totals_ms[cat] = sum(
                    float(s.elapsed_time(e)) for s, e in self._pending_cuda[cat]
                )
        else:
            for cat in self.CATEGORIES:
                totals_ms[cat] = float(self._cpu_ms[cat])

        grand = sum(totals_ms.values())
        breakdown = {}
        for cat in self.CATEGORIES:
            ms = totals_ms[cat]
            cnt = self._counts[cat]
            breakdown[cat] = {
                "total_ms": round(ms, 3),
                "calls": cnt,
                "avg_ms_per_call": round(ms / cnt, 4) if cnt > 0 else 0.0,
                "share_pct": round((ms / grand) * 100.0, 2) if grand > 0 else 0.0,
            }
        return {
            "measured_module_sum_ms": round(grand, 3),
            "modules": breakdown,
        }


def _extract_top_kernels(prof: Any, use_cuda: bool, top_k: int = 15) -> list[dict[str, Any]]:
    """从 torch.profiler 提取轻量 Top-K 算子汇总，不导出 Chrome trace。"""
    avgs = prof.key_averages()
    rows = []
    for item in avgs:
        cuda_us = getattr(item, "self_device_time_total", None)
        if cuda_us is None:
            cuda_us = getattr(item, "self_cuda_time_total", 0.0)
        cpu_us = getattr(item, "self_cpu_time_total", 0.0)
        primary_us = float(cuda_us) if use_cuda else float(cpu_us)
        if primary_us <= 0.0:
            continue
        rows.append(
            {
                "name": str(item.key)[:120],
                "calls": int(item.count),
                "self_cuda_ms": round(float(cuda_us) / 1000.0, 3),
                "self_cpu_ms": round(float(cpu_us) / 1000.0, 3),
                "_sort_us": primary_us,
            }
        )
    rows.sort(key=lambda r: r["_sort_us"], reverse=True)
    total_us = sum(r["_sort_us"] for r in rows) or 1.0
    out = []
    for r in rows[:top_k]:
        out.append(
            {
                "name": r["name"],
                "calls": r["calls"],
                "self_cuda_ms": r["self_cuda_ms"],
                "self_cpu_ms": r["self_cpu_ms"],
                "share_pct": round((r["_sort_us"] / total_us) * 100.0, 2),
            }
        )
    return out


# ---------------------------------------------------------------------------
# 模型构建（真实 1.3B 权重 vs CPU 缩微真实模块）
# ---------------------------------------------------------------------------


def _build_dry_run_components(device: torch.device, dtype: torch.dtype):
    """基于 ./minWM/ 真实 CausalWan21Model + Wan21Adapter + CMSolver 构造缩微 CPU 模型。"""
    from minwm.engine.inference.samplers import CMSolver
    from minwm.modeling.wan21.adapter import Wan21Adapter
    from minwm.modeling.wan21.causal import CausalWan21Model
    from minwm.sampling.schedulers import FlowMatchingScheduler

    model = CausalWan21Model(
        model_type="t2v",
        patch_size=(1, 2, 2),
        text_len=16,
        in_dim=16,
        dim=64,
        ffn_dim=128,
        freq_dim=32,
        text_dim=32,
        out_dim=16,
        num_heads=4,
        num_layers=2,
        local_attn_size=20,
        sink_size=0,
        qk_norm=True,
        cross_attn_norm=True,
        use_prope=True,
        num_frame_per_block=4,
    ).to(device=device, dtype=dtype)
    model.eval()

    adapter = Wan21Adapter(causal=True, text_len=16, text_dim=32, dtype=str(dtype).split(".")[-1])
    scheduler = FlowMatchingScheduler(
        num_train_timesteps=1000,
        shift=5.0,
        sigma_min=0.0,
        extra_one_step=True,
    )
    sampler = CMSolver(scheduler, [1000, 750, 500, 250], warp_denoising_step=True)
    return model, adapter, sampler, scheduler


def _load_real_infer_components(
    base_dir: Path,
    stage_ckpt: Path,
    device: torch.device,
    dtype: torch.dtype,
    keep_text_encoder_on_gpu: bool,
):
    """加载真实 Wan2.1-1.3B CausalWan21Model、Wan21TextEncoder、Wan21VAE 与 CMSolver。"""
    from minwm.engine.checkpoint import load_model_weights
    from minwm.engine.inference.samplers import CMSolver
    from minwm.modeling.build import build_model
    from minwm.modeling.wan21.adapter import Wan21Adapter
    from minwm.modeling.wan21.text_encoder import Wan21TextEncoder
    from minwm.modeling.wan21.vae import Wan21VAE
    from minwm.sampling.schedulers import FlowMatchingScheduler

    model = build_model(
        {
            "type": "CausalWan21Model",
            "_from_pretrained": str(base_dir),
            "use_prope": True,
            "num_frame_per_block": 4,
            "local_attn_size": 20,
            "low_cpu_mem_usage": False,
        }
    )
    load_model_weights(model, str(stage_ckpt), key="auto", prefer_ema=True, strict=True)
    model = model.to(device=device, dtype=dtype).eval()

    text_encoder = Wan21TextEncoder(
        checkpoint_path=str(base_dir / "models_t5_umt5-xxl-enc-bf16.pth"),
        tokenizer_path=str(base_dir / "google/umt5-xxl/"),
        text_len=512,
    ).eval()
    if keep_text_encoder_on_gpu and device.type == "cuda":
        text_encoder = text_encoder.to(device)
    else:
        text_encoder = text_encoder.to("cpu")

    vae = Wan21VAE(
        vae_pth=str(base_dir / "Wan2.1_VAE.pth"),
        device=device,
        dtype=dtype,
    )

    adapter = Wan21Adapter(
        causal=True,
        text_len=512,
        text_dim=4096,
        dtype="bfloat16" if dtype == torch.bfloat16 else "float32",
        text_encoder=text_encoder,
    )
    scheduler = FlowMatchingScheduler(
        num_train_timesteps=1000,
        shift=5.0,
        sigma_min=0.0,
        extra_one_step=True,
    )
    sampler = CMSolver(scheduler, [1000, 750, 500, 250], warp_denoising_step=True)
    return model, text_encoder, vae, adapter, sampler


# ---------------------------------------------------------------------------
# 推理 Profiling（--mode infer）
# ---------------------------------------------------------------------------


def _run_infer_single_length(
    *,
    model: nn.Module,
    adapter: Any,
    sampler: Any,
    cond: dict[str, Any],
    num_frames: int,
    latent_h: int,
    latent_w: int,
    device: torch.device,
    dtype: torch.dtype,
    hook_profiler: DiTBlockHookProfiler | None = None,
    profile_block_idx: int | None = None,
) -> dict[str, Any]:
    """对指定 latent 帧数执行完整 KV-Cache 自回归去噪并采集逐块耗时与峰值显存。"""
    from minwm.processors.camera import make_camera_tensors

    num_frame_per_block = int(getattr(model, "num_frame_per_block", 4))
    if num_frames % num_frame_per_block != 0:
        raise ValueError(f"num_frames={num_frames} 必须能被 num_frame_per_block={num_frame_per_block} 整除")

    patch_h, patch_w = model.patch_size[1], model.patch_size[2]
    frame_seqlen = (latent_h // patch_h) * (latent_w // patch_w)
    seq_len = num_frames * frame_seqlen
    num_blocks = num_frames // num_frame_per_block
    local_attn_size = int(getattr(model, "local_attn_size", -1))

    traj_str = f"w*{num_frames - 1}"
    viewmats, ks = make_camera_tensors(traj_str, device=device, dtype=dtype)
    noise = torch.randn((1, num_frames, 16, latent_h, latent_w), device=device, dtype=dtype)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        mem_before_cache = torch.cuda.memory_allocated(device)
    else:
        mem_before_cache = 0

    with _EventTimer(device) as t_cache:
        cache = adapter.rollout_init_cache(
            model,
            batch_size=1,
            num_frames=num_frames,
            frame_seqlen=frame_seqlen,
            seq_len=seq_len,
            dtype=dtype,
            device=device,
            cond=cond,
            use_prope_cache=True,
            use_local_window=True,
        )

    mem_after_cache = torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
    cache_delta_gib = round((mem_after_cache - mem_before_cache) / (1024**3), 4)

    output = torch.zeros_like(noise)
    block_stats: list[dict[str, Any]] = []
    top_kernels: list[dict[str, Any]] = []

    if hook_profiler is not None:
        hook_profiler.reset()
        hook_profiler.enabled = True

    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=dtype)
        if device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
        else nullcontext()
    )

    with torch.no_grad(), autocast_ctx:
        for block_idx in range(num_blocks):
            f_start = block_idx * num_frame_per_block
            f_end = f_start + num_frame_per_block
            frame_slice = slice(f_start, f_end)
            vm_chunk = viewmats[:, frame_slice]
            ks_chunk = ks[:, frame_slice]
            meta = {
                "block_idx": block_idx,
                "f_start": f_start,
                "f_end": f_end,
                "frame_seqlen": frame_seqlen,
                "seq_len": seq_len,
                "current_start": f_start * frame_seqlen,
                "context_noise": 0,
            }

            def _forward(noisy_block: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
                return adapter.rollout_forward(
                    model,
                    noisy_block=noisy_block,
                    timestep=timestep,
                    cache=cache,
                    cond=cond,
                    meta=meta,
                    viewmats=vm_chunk,
                    Ks=ks_chunk,
                )

            do_prof = profile_block_idx is not None and block_idx == profile_block_idx
            if do_prof:
                activities = [torch.profiler.ProfilerActivity.CPU]
                if device.type == "cuda":
                    activities.append(torch.profiler.ProfilerActivity.CUDA)
                with torch.profiler.profile(activities=activities, record_shapes=False) as prof:
                    with _EventTimer(device) as t_denoise:
                        clean = sampler.step(
                            forward=_forward,
                            noise=noise[:, frame_slice],
                            batch_size=1,
                            num_frames=num_frame_per_block,
                            device=device,
                        )
                top_kernels = _extract_top_kernels(prof, use_cuda=(device.type == "cuda"), top_k=15)
            else:
                with _EventTimer(device) as t_denoise:
                    clean = sampler.step(
                        forward=_forward,
                        noise=noise[:, frame_slice],
                        batch_size=1,
                        num_frames=num_frame_per_block,
                        device=device,
                    )

            output[:, frame_slice] = clean

            with _EventTimer(device) as t_refresh:
                adapter.rollout_refresh_cache(
                    model,
                    clean_block=clean,
                    cache=cache,
                    cond=cond,
                    meta=meta,
                    viewmats=vm_chunk,
                    Ks=ks_chunk,
                )

            blk_peak_gib = (
                round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
                if device.type == "cuda"
                else 0.0
            )
            block_stats.append(
                {
                    "block_idx": block_idx,
                    "frames": [f_start, f_end],
                    "eviction_active": bool(local_attn_size != -1 and f_end > local_attn_size),
                    "denoise_4step_ms": round(t_denoise.elapsed_ms, 3),
                    "refresh_cache_ms": round(t_refresh.elapsed_ms, 3),
                    "total_block_ms": round(t_denoise.elapsed_ms + t_refresh.elapsed_ms, 3),
                    "peak_mem_gib": blk_peak_gib,
                }
            )

    if hook_profiler is not None:
        hook_profiler.enabled = False

    peak_mem_gib = (
        round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
        if device.type == "cuda"
        else 0.0
    )

    # 释放 cache 以免影响后续 VAE 或下一 sweep 点
    del cache
    _cleanup_cuda()

    total_dit_ms = sum(b["total_block_ms"] for b in block_stats)
    steady_blocks = block_stats[1:] if len(block_stats) > 1 else block_stats
    steady_block_ms = sum(b["total_block_ms"] for b in steady_blocks) / len(steady_blocks)
    pixel_frames_per_block = num_frame_per_block * 4  # 4 latent frames -> 16 pixel frames (稳态增量)
    steady_fps_dit_only = (
        round(pixel_frames_per_block / (steady_block_ms / 1000.0), 3)
        if steady_block_ms > 0
        else 0.0
    )

    return {
        "status": "ok",
        "num_latent_frames": num_frames,
        "num_pixel_frames": 1 + (num_frames - 1) * 4,
        "latent_hw": [latent_h, latent_w],
        "frame_seqlen": frame_seqlen,
        "local_attn_size": local_attn_size,
        "eviction_triggered": bool(local_attn_size != -1 and num_frames > local_attn_size),
        "kv_cache_alloc_ms": round(t_cache.elapsed_ms, 3),
        "kv_cache_delta_gib": cache_delta_gib,
        "total_dit_ms": round(total_dit_ms, 3),
        "ms_per_latent_frame": round(total_dit_ms / num_frames, 3),
        "steady_block_ms": round(steady_block_ms, 3),
        "steady_fps_dit_only": steady_fps_dit_only,
        "peak_mem_gib": peak_mem_gib,
        "blocks": block_stats,
        "top_kernels": top_kernels,
        "_output_latents": output,
    }


def run_infer_profiling(
    *,
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """执行完整推理 Profiling：阶段拆解、双口径 TTFT、30 层 hook、Top-15 kernel 与长度扫描。"""
    sample_prompt = (
        "A serene garden path winds through manicured greenery, leading toward a dark building "
        "under a soft overcast sky. Camera pans gently forward."
    )
    frame_sweep = [int(x.strip()) for x in args.frame_sweep.split(",") if x.strip()]

    if args.dry_run_cpu:
        model, adapter, sampler, _ = _build_dry_run_components(device, dtype)
        vae = None
        latent_h, latent_w = 8, 8  # 缩微分辨率 -> 4x4=16 tokens/frame
        base_frames = 20
        text_encode_mode = "cpu_dry_run_zero_context"
        with _EventTimer(device) as t_txt:
            cond = {"context": adapter.encode_text(None, batch_size=1, device=device)}
        text_encode_ms = round(t_txt.elapsed_ms, 3)
        text_encode_peak_gib = 0.0
    else:
        base_dir, stage_ckpt = _download_checkpoints(Path(args.ckpt_dir), args.skip_download)
        model, text_encoder, vae, adapter, sampler = _load_real_infer_components(
            base_dir=base_dir,
            stage_ckpt=stage_ckpt,
            device=device,
            dtype=dtype,
            keep_text_encoder_on_gpu=args.keep_text_encoder_on_gpu,
        )
        latent_h, latent_w = 60, 104  # 480x832
        base_frames = 20
        text_encode_mode = "gpu_resident" if args.keep_text_encoder_on_gpu else "cpu_offload_on_demand"

        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
        with _EventTimer(device) as t_txt:
            if not args.keep_text_encoder_on_gpu and device.type == "cuda":
                text_encoder.to(device)
                adapter._text_encoder_device = device
                try:
                    ctx = [c.to(device=device, dtype=dtype) for c in text_encoder([sample_prompt])]
                finally:
                    text_encoder.to("cpu")
                    adapter._text_encoder_device = torch.device("cpu")
                    _cleanup_cuda()
            else:
                ctx = [c.to(device=device, dtype=dtype) for c in text_encoder([sample_prompt])]
        cond = {"context": ctx}
        text_encode_ms = round(t_txt.elapsed_ms, 3)
        text_encode_peak_gib = (
            round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
            if device.type == "cuda"
            else 0.0
        )

    # 1) 基准 20 帧详细 Profiling（含 30 层模块 hook + 单块 Top-15 CUDA kernel）
    hook_profiler = DiTBlockHookProfiler(model, device)
    hook_profiler.attach()
    try:
        base_res = _run_infer_single_length(
            model=model,
            adapter=adapter,
            sampler=sampler,
            cond=cond,
            num_frames=base_frames,
            latent_h=latent_h,
            latent_w=latent_w,
            device=device,
            dtype=dtype,
            hook_profiler=hook_profiler,
            profile_block_idx=1 if base_frames >= 8 else 0,
        )
        dit_module_breakdown = hook_profiler.summarize()
    finally:
        hook_profiler.detach()

    latents_full = base_res.pop("_output_latents")

    # 2) VAE 解码耗时（首块 4 latent 帧 + 全序列 20 latent 帧）
    if vae is not None:
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad(), _EventTimer(device) as t_vae_blk0:
            _v0 = adapter.decode_latents(vae, latents_full[:, :4])
        del _v0
        _cleanup_cuda()

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad(), _EventTimer(device) as t_vae_full:
            _vf = adapter.decode_latents(vae, latents_full)
        vae_peak_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
        del _vf
        _cleanup_cuda()
        vae_first_block_ms = round(t_vae_blk0.elapsed_ms, 3)
        vae_full_ms = round(t_vae_full.elapsed_ms, 3)
    else:
        vae_first_block_ms = 0.0
        vae_full_ms = 0.0
        vae_peak_gib = 0.0

    del latents_full
    _cleanup_cuda()

    blk0 = base_res["blocks"][0]
    ttft_denoise_only_ms = blk0["denoise_4step_ms"]
    ttft_denoise_plus_refresh_ms = blk0["total_block_ms"]
    ttft_e2e_ms = (
        text_encode_ms
        + base_res["kv_cache_alloc_ms"]
        + blk0["denoise_4step_ms"]
        + vae_first_block_ms
    )
    total_e2e_ms = text_encode_ms + base_res["kv_cache_alloc_ms"] + base_res["total_dit_ms"] + vae_full_ms
    steady_fps_e2e = (
        round(base_res["num_pixel_frames"] / ((base_res["total_dit_ms"] + vae_full_ms) / 1000.0), 3)
        if (base_res["total_dit_ms"] + vae_full_ms) > 0
        else 0.0
    )

    # 3) 长度扩展曲线（--frame-sweep）
    sweep_results: list[dict[str, Any]] = []
    for nf in frame_sweep:
        if nf == base_frames:
            sweep_results.append(
                {
                    "num_latent_frames": base_res["num_latent_frames"],
                    "num_pixel_frames": base_res["num_pixel_frames"],
                    "eviction_triggered": base_res["eviction_triggered"],
                    "status": "ok",
                    "kv_cache_delta_gib": base_res["kv_cache_delta_gib"],
                    "peak_mem_gib": base_res["peak_mem_gib"],
                    "total_dit_ms": base_res["total_dit_ms"],
                    "ms_per_latent_frame": base_res["ms_per_latent_frame"],
                    "steady_fps_dit_only": base_res["steady_fps_dit_only"],
                }
            )
            continue

        try:
            r = _run_infer_single_length(
                model=model,
                adapter=adapter,
                sampler=sampler,
                cond=cond,
                num_frames=nf,
                latent_h=latent_h,
                latent_w=latent_w,
                device=device,
                dtype=dtype,
                hook_profiler=None,
                profile_block_idx=None,
            )
            r.pop("_output_latents", None)
            sweep_results.append(
                {
                    "num_latent_frames": r["num_latent_frames"],
                    "num_pixel_frames": r["num_pixel_frames"],
                    "eviction_triggered": r["eviction_triggered"],
                    "status": "ok",
                    "kv_cache_delta_gib": r["kv_cache_delta_gib"],
                    "peak_mem_gib": r["peak_mem_gib"],
                    "total_dit_ms": r["total_dit_ms"],
                    "ms_per_latent_frame": r["ms_per_latent_frame"],
                    "steady_fps_dit_only": r["steady_fps_dit_only"],
                }
            )
        except Exception as exc:
            if _is_oom_error(exc):
                _cleanup_cuda()
                sweep_results.append(
                    {
                        "num_latent_frames": nf,
                        "num_pixel_frames": 1 + (nf - 1) * 4,
                        "eviction_triggered": bool(nf > 20),
                        "status": "oom",
                        "error": str(exc)[:300],
                    }
                )
            else:
                raise

    # 释放推理模型，方便 --mode all 衔接训练
    del model
    if vae is not None:
        del vae
    _cleanup_cuda()

    return {
        "text_encode_mode": text_encode_mode,
        "stages_ms": {
            "text_encode_ms": text_encode_ms,
            "kv_cache_alloc_ms": base_res["kv_cache_alloc_ms"],
            "dit_all_blocks_ms": base_res["total_dit_ms"],
            "vae_first_block_4f_ms": vae_first_block_ms,
            "vae_full_20f_ms": vae_full_ms,
            "total_e2e_ms": round(total_e2e_ms, 3),
        },
        "memory_gib": {
            "text_encode_peak_gib": text_encode_peak_gib,
            "kv_cache_delta_gib": base_res["kv_cache_delta_gib"],
            "dit_peak_gib": base_res["peak_mem_gib"],
            "vae_decode_peak_gib": vae_peak_gib,
        },
        "latency_and_fps": {
            "ttft_denoise_only_s": round(ttft_denoise_only_ms / 1000.0, 4),
            "ttft_denoise_plus_refresh_s": round(ttft_denoise_plus_refresh_ms / 1000.0, 4),
            "ttft_e2e_s": round(ttft_e2e_ms / 1000.0, 4),
            "paper_table1_a800_ref_s": 1.137,
            "steady_block_ms": base_res["steady_block_ms"],
            "steady_fps_dit_only": base_res["steady_fps_dit_only"],
            "steady_fps_e2e": steady_fps_e2e,
        },
        "per_block_breakdown": base_res["blocks"],
        "dit_module_breakdown": dit_module_breakdown,
        "top_15_kernels_block1": base_res["top_kernels"],
        "frame_sweep": sweep_results,
    }


# ---------------------------------------------------------------------------
# 训练 Profiling（--mode train）
# ---------------------------------------------------------------------------


def _profile_single_train_config(
    *,
    name: str,
    model: nn.Module,
    adapter: Any,
    scheduler: Any,
    height_pix: int,
    width_pix: int,
    num_lat_frames: int,
    warmup_steps: int,
    measure_steps: int,
    device: torch.device,
    dtype: torch.dtype,
    text_dim: int,
) -> dict[str, Any]:
    """对单一训练分辨率/帧数配置测量 Step 0（含 flex_attention 编译）与稳态前反向/优化器耗时。"""
    from minwm.engine.training.losses import FlowMatchingLoss
    from minwm.processors.camera import make_camera_tensors

    # 必须清空缓存的 block_mask，确保新分辨率/帧数重建正确形状
    model.block_mask = None
    model.train()
    if hasattr(model, "_set_gradient_checkpointing"):
        model._set_gradient_checkpointing(value=True)

    lat_h, lat_w = height_pix // 8, width_pix // 8
    num_pix_frames = 1 + (num_lat_frames - 1) * 4
    loss_fn = FlowMatchingLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-6, betas=(0.0, 0.999), weight_decay=0.01)

    clean = torch.randn((1, num_lat_frames, 16, lat_h, lat_w), device=device, dtype=dtype)
    noise = torch.randn_like(clean)
    viewmats, ks = make_camera_tensors(f"w*{num_lat_frames - 1}", device=device, dtype=dtype)
    context = [torch.zeros((16, text_dim), device=device, dtype=dtype)]

    # 块级共享时间步（与 Stage 1 AR-TF 一致）
    num_blk = num_lat_frames // int(getattr(model, "num_frame_per_block", 4))
    t_blk = scheduler.sample_timesteps(1, num_blk, device, uniform_across_frames=False)
    timestep = t_blk.repeat_interleave(4, dim=1)
    noisy = scheduler.add_noise(clean.flatten(0, 1), noise.flatten(0, 1), timestep.flatten(0, 1)).unflatten(
        0, (1, num_lat_frames)
    )
    target = scheduler.training_target(clean, noise)
    weight = scheduler.training_weight(timestep.flatten(0, 1)).unflatten(0, (1, num_lat_frames)).reshape(
        1, num_lat_frames, 1, 1, 1
    )
    batch = {
        "clean": clean,
        "noisy": noisy,
        "timestep": timestep,
        "target": target,
        "weight": weight,
        "context": context,
        "viewmats": viewmats,
        "Ks": ks,
    }

    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=dtype)
        if device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
        else nullcontext()
    )

    total_steps = 1 + warmup_steps + measure_steps
    step_records: list[dict[str, float]] = []

    try:
        for step_idx in range(total_steps):
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)

            optimizer.zero_grad(set_to_none=True)
            with _EventTimer(device) as t_fwd, autocast_ctx:
                pred = adapter.denoise(
                    model,
                    noisy=noisy,
                    timestep=timestep,
                    context=context,
                    clean=clean,
                    viewmats=viewmats,
                    Ks=ks,
                )
                loss = loss_fn(pred, batch, scheduler)

            if not torch.isfinite(loss):
                raise RuntimeError(f"[ERROR] 训练 Profiling 配置 {name} Step {step_idx} 出现 NaN/Inf Loss!")

            with _EventTimer(device) as t_bwd:
                loss.backward()

            with _EventTimer(device) as t_opt:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                optimizer.step()

            peak_gib = (
                round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
                if device.type == "cuda"
                else 0.0
            )
            step_records.append(
                {
                    "step": step_idx,
                    "forward_ms": round(t_fwd.elapsed_ms, 3),
                    "backward_ms": round(t_bwd.elapsed_ms, 3),
                    "optim_ms": round(t_opt.elapsed_ms, 3),
                    "total_ms": round(t_fwd.elapsed_ms + t_bwd.elapsed_ms + t_opt.elapsed_ms, 3),
                    "peak_mem_gib": peak_gib,
                    "loss": round(float(loss.detach().float().item()), 6),
                }
            )
    except Exception as exc:
        if _is_oom_error(exc):
            del optimizer
            _cleanup_cuda()
            return {
                "name": name,
                "resolution_hw": [height_pix, width_pix],
                "num_latent_frames": num_lat_frames,
                "num_pixel_frames": num_pix_frames,
                "status": "oom",
                "error": str(exc)[:300],
            }
        if device.type == "cpu" and isinstance(exc, NotImplementedError) and "FlexAttention" in str(exc):
            del optimizer
            return {
                "name": name,
                "resolution_hw": [height_pix, width_pix],
                "num_latent_frames": num_lat_frames,
                "num_pixel_frames": num_pix_frames,
                "status": "cpu_unsupported",
                "error": str(exc)[:300],
            }
        raise

    step0 = step_records[0]
    steady = step_records[1 + warmup_steps :]
    avg_fwd = sum(r["forward_ms"] for r in steady) / len(steady)
    avg_bwd = sum(r["backward_ms"] for r in steady) / len(steady)
    avg_opt = sum(r["optim_ms"] for r in steady) / len(steady)
    avg_tot = sum(r["total_ms"] for r in steady) / len(steady)
    steady_peak = max(r["peak_mem_gib"] for r in steady)

    del optimizer
    _cleanup_cuda()

    return {
        "name": name,
        "resolution_hw": [height_pix, width_pix],
        "num_latent_frames": num_lat_frames,
        "num_pixel_frames": num_pix_frames,
        "status": "ok",
        "step0_compile_inclusive": step0,
        "steady_avg": {
            "warmup_steps": warmup_steps,
            "measure_steps": measure_steps,
            "forward_ms": round(avg_fwd, 3),
            "backward_ms": round(avg_bwd, 3),
            "optim_ms": round(avg_opt, 3),
            "total_ms": round(avg_tot, 3),
            "peak_mem_gib": steady_peak,
            "latent_frames_per_sec": round(num_lat_frames / (avg_tot / 1000.0), 3) if avg_tot > 0 else 0.0,
            "pixel_frames_per_sec": round(num_pix_frames / (avg_tot / 1000.0), 3) if avg_tot > 0 else 0.0,
        },
    }


def run_train_profiling(
    *,
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """执行训练 Profiling：对比缩微分辨率 (256x448, 12f) 与全分辨率 (480x832, 20f)。"""
    from minwm.modeling.build import build_model
    from minwm.modeling.wan21.adapter import Wan21Adapter
    from minwm.sampling.schedulers import FlowMatchingScheduler

    if args.dry_run_cpu:
        model, adapter, _, scheduler = _build_dry_run_components(device, dtype)
        text_dim = 32
        configs = [
            ("dry_run_small_64x64_8f", 64, 64, 8),
            ("dry_run_medium_64x64_12f", 64, 64, 12),
        ]
        warmup = 1
        measure = 2
    else:
        base_dir, _ = _download_checkpoints(Path(args.ckpt_dir), args.skip_download)
        model = build_model(
            {
                "type": "CausalWan21Model",
                "_from_pretrained": str(base_dir),
                "use_prope": True,
                "num_frame_per_block": 4,
                "local_attn_size": 20,
                "low_cpu_mem_usage": False,
            }
        ).to(device=device, dtype=dtype)
        adapter = Wan21Adapter(causal=True, text_len=512, text_dim=4096, dtype="bfloat16")
        scheduler = FlowMatchingScheduler(
            num_train_timesteps=1000,
            shift=5.0,
            sigma_min=0.0,
            extra_one_step=True,
        )
        text_dim = 4096
        configs = [
            ("overfit_256x448_12f", 256, 448, 12),
            ("fullres_480x832_20f", 480, 832, 20),
        ]
        warmup = args.train_warmup_steps
        measure = args.train_measure_steps

    results = []
    for name, h_pix, w_pix, nf in configs:
        print(f"[INFO] 正在采集训练 Profiling: {name} ({h_pix}x{w_pix}, {nf} latent frames) ...", flush=True)
        res = _profile_single_train_config(
            name=name,
            model=model,
            adapter=adapter,
            scheduler=scheduler,
            height_pix=h_pix,
            width_pix=w_pix,
            num_lat_frames=nf,
            warmup_steps=warmup,
            measure_steps=measure,
            device=device,
            dtype=dtype,
            text_dim=text_dim,
        )
        results.append(res)

    del model
    _cleanup_cuda()
    return {"configs": results}


# ---------------------------------------------------------------------------
# Markdown 汇总生成与 Drive 同步
# ---------------------------------------------------------------------------


def _render_markdown_summary(report: dict[str, Any]) -> str:
    env = report["env"]
    lines = [
        "# Wan2.1-1.3B Action2V 硬件级 Profiling 汇总报告",
        "",
        f"- **采样时间 (UTC)**：`{env['timestamp_utc']}`",
        f"- **运行模式**：`{report['mode']}`（`dry_run_cpu={report['dry_run_cpu']}`）",
        f"- **硬件**：`{env['gpu_name']}`（显存 `{env['gpu_memory_gib']} GiB`，SM `{env['gpu_capability']}`）",
        f"- **环境**：Python `{env['python_version']}` / PyTorch `{env['torch_version']}` / CUDA `{env['cuda_version']}`",
        f"- **注意力后端**：`{env['active_attention_backend']}`（FA2=`{env['flash_attn_2_available']}`, FA3=`{env['flash_attn_3_available']}`, FlexAttn=`{env['flex_attention_available']}`）",
        "",
    ]

    if "infer" in report:
        inf = report["infer"]
        st = inf["stages_ms"]
        mem = inf["memory_gib"]
        lf = inf["latency_and_fps"]
        lines.extend(
            [
                "## 一、推理阶段耗时与双口径 TTFT / 稳态 FPS",
                "",
                f"- **文本编码模式**：`{inf['text_encode_mode']}`",
                "",
                "| 指标 | 实测值 | 说明 |",
                "| --- | --- | --- |",
                f"| **TTFT（仅首块 4 步去噪，不含 VAE）** | **`{lf['ttft_denoise_only_s']} s`** | 直接对齐论文 Table 1（单卡 A800 参考 `{lf['paper_table1_a800_ref_s']} s`） |",
                f"| **TTFT（首块去噪 + cache refresh）** | `{lf['ttft_denoise_plus_refresh_s']} s` | 含首块 `t=0` 第 5 次 DiT 前向 |",
                f"| **TTFT（端到端首块出帧）** | **`{lf['ttft_e2e_s']} s`** | 文本编码 + KV Cache 预分配 + 首块去噪 + 首块 4 帧 VAE 解码 |",
                f"| **稳态生成 FPS（仅 DiT）** | **`{lf['steady_fps_dit_only']} fps`** | 稳态单块耗时 `{lf['steady_block_ms']} ms`（16 像素帧/块） |",
                f"| **稳态生成 FPS（含全序列 VAE）** | `{lf['steady_fps_e2e']} fps` | 含 77 帧总 DiT + 全序列 VAE 解码 |",
                "",
                "### 1.1 阶段耗时与显存账单",
                "",
                "| 阶段 | 耗时 (ms) | 峰值 / 增量显存 (GiB) |",
                "| --- | --- | --- |",
                f"| `umt5-xxl` 文本编码 | `{st['text_encode_ms']}` | 峰值 `{mem['text_encode_peak_gib']}` |",
                f"| 双套 KV Cache 预分配 | `{st['kv_cache_alloc_ms']}` | 增量 `{mem['kv_cache_delta_gib']}` |",
                f"| DiT 全块去噪 + 刷新 | `{st['dit_all_blocks_ms']}` | 峰值 `{mem['dit_peak_gib']}` |",
                f"| 3D VAE 首块 (4f) 解码 | `{st['vae_first_block_4f_ms']}` | — |",
                f"| 3D VAE 全序列 (20f) 解码 | `{st['vae_full_20f_ms']}` | 峰值 `{mem['vae_decode_peak_gib']}` |",
                f"| **端到端总耗时** | **`{st['total_e2e_ms']}`** | — |",
                "",
                "### 1.2 DiT 模块耗时占比（Hook 统计）",
                "",
                "| 模块 | 累计耗时 (ms) | 调用次数 | 单次均值 (ms) | 占比 (%) |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for cat, m in inf["dit_module_breakdown"]["modules"].items():
            lines.append(
                f"| `{cat}` | `{m['total_ms']}` | `{m['calls']}` | `{m['avg_ms_per_call']}` | **`{m['share_pct']}%`** |"
            )

        lines.extend(
            [
                "",
                "### 1.3 单块 Top-15 算子热点（`torch.profiler` 轻量汇总）",
                "",
                "| # | 算子名 | 调用次数 | Self CUDA (ms) | Self CPU (ms) | 占比 (%) |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for idx, k in enumerate(inf["top_15_kernels_block1"], 1):
            lines.append(
                f"| {idx} | `{k['name']}` | `{k['calls']}` | `{k['self_cuda_ms']}` | `{k['self_cpu_ms']}` | `{k['share_pct']}%` |"
            )

        lines.extend(
            [
                "",
                "### 1.4 长度扩展曲线（`--frame-sweep`）",
                "",
                "| Latent 帧 | 像素帧 | 触发驱逐 (>20) | 状态 | KV 增量 (GiB) | 峰值显存 (GiB) | 总 DiT (ms) | 单帧延迟 (ms/lat) | 稳态 FPS (DiT) |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for s in inf["frame_sweep"]:
            if s["status"] == "ok":
                lines.append(
                    f"| `{s['num_latent_frames']}` | `{s['num_pixel_frames']}` | `{s['eviction_triggered']}` | `ok` | "
                    f"`{s['kv_cache_delta_gib']}` | `{s['peak_mem_gib']}` | `{s['total_dit_ms']}` | "
                    f"`{s['ms_per_latent_frame']}` | `{s['steady_fps_dit_only']}` |"
                )
            else:
                lines.append(
                    f"| `{s['num_latent_frames']}` | `{s['num_pixel_frames']}` | `{s['eviction_triggered']}` | **`oom`** | — | — | — | — | — |"
                )
        lines.append("")

    if "train" in report:
        lines.extend(
            [
                "## 二、训练性能与显存账单（Stage 1 因果 TF + `gradient_checkpointing=True`）",
                "",
                "| 配置 | 分辨率 / 帧数 | 状态 | Step 0 总耗时 (ms, 含编译) | 稳态 Forward (ms) | 稳态 Backward (ms) | 稳态 Optim (ms) | 稳态总耗时 (ms) | 峰值显存 (GiB) | 吞吐 (pixel frames/s) |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for c in report["train"]["configs"]:
            res_str = f"{c['resolution_hw'][0]}×{c['resolution_hw'][1]} / {c['num_latent_frames']}f"
            if c["status"] == "ok":
                s0 = c["step0_compile_inclusive"]
                st = c["steady_avg"]
                lines.append(
                    f"| `{c['name']}` | `{res_str}` | `ok` | `{s0['total_ms']}` | "
                    f"`{st['forward_ms']}` | `{st['backward_ms']}` | `{st['optim_ms']}` | "
                    f"**`{st['total_ms']}`** | **`{st['peak_mem_gib']}`** | `{st['pixel_frames_per_sec']}` |"
                )
            else:
                lines.append(
                    f"| `{c['name']}` | `{res_str}` | **`{c['status']}`** | — | — | — | — | — | — | — |"
                )
        lines.append("")

    return "\n".join(lines) + "\n"


def _sync_lightweight_outputs(local_out: Path, drive_out: Path | None) -> None:
    if drive_out is None:
        return
    # 避免同名子目录双层嵌套（例如 drive_out 已经以 profile_wan21 结尾）
    dst = drive_out if drive_out.name == local_out.name else (drive_out / local_out.name)
    dst.mkdir(parents=True, exist_ok=True)
    for fname in ("profile_report.json", "profile_summary.md"):
        src = local_out / fname
        if src.is_file():
            shutil.copy2(src, dst / fname)
            print(f"[INFO] 已同步轻量产物至 Drive: {dst / fname}", flush=True)


def _maybe_unassign_colab(auto_unassign: bool) -> None:
    if not auto_unassign:
        return
    try:
        from google.colab import runtime  # type: ignore

        print("[INFO] 正在调用 google.colab.runtime.unassign() 释放算力...", flush=True)
        runtime.unassign()
    except ImportError:
        print("[WARN] 未检测到 google.colab.runtime，跳过 --auto-unassign。", flush=True)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    default_minwm = Path(__file__).resolve().parents[2] / "minWM"
    parser = argparse.ArgumentParser(description="Wan2.1-1.3B Action2V 硬件级 Profiling 脚本")
    parser.add_argument("--mode", choices=["infer", "train", "all"], default="infer")
    parser.add_argument("--minwm-dir", type=str, default=str(default_minwm))
    parser.add_argument("--ckpt-dir", type=str, default="/content/checkpoints")
    parser.add_argument("--output-dir", type=str, default="/content/repro_outputs/profile_wan21")
    parser.add_argument("--drive-out", type=str, default=None)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--auto-unassign", action="store_true")
    parser.add_argument("--dry-run-cpu", action="store_true")
    parser.add_argument("--frame-sweep", type=str, default="8,12,20,28")
    parser.add_argument("--keep-text-encoder-on-gpu", action="store_true")
    parser.add_argument("--train-warmup-steps", type=int, default=2)
    parser.add_argument("--train-measure-steps", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    minwm_dir = Path(args.minwm_dir)
    _ensure_minwm_on_path(minwm_dir)

    if args.dry_run_cpu:
        # 仅限 CPU 冒烟模式禁用 Dynamo/Inductor，规避 CPU 环境下 flex_attention 编译 Bug；
        # 真实 GPU 运行时不触发此分支，完整保留 flex_attention 编译与 Step 0 计时。
        import torch._dynamo

        torch._dynamo.config.disable = True
        device = torch.device("cpu")
        dtype = torch.float32
        local_out = Path(args.output_dir)
        if str(local_out).startswith("/content/"):
            # 本地 CPU 冒烟默认落盘 /tmp，避免无 /content 权限报错
            local_out = Path("/tmp/profile_wan21_dry_run")
        run_mode = "all" if args.mode == "infer" else args.mode
        # dry-run 默认同时冒烟 infer + train 两条完整路径
        if "--mode" not in sys.argv:
            run_mode = "all"
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("[ERROR] 非 --dry-run-cpu 模式必须运行在 CUDA GPU 上，禁止静默退化至 CPU！")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("[ERROR] 当前 GPU 不支持 bfloat16，禁止静默降级至 fp32！")
        _assert_not_drive_path(Path(args.ckpt_dir), "ckpt_dir")
        device = torch.device("cuda:0")
        dtype = torch.bfloat16
        local_out = Path(args.output_dir)
        run_mode = args.mode

    local_out.mkdir(parents=True, exist_ok=True)
    env_info = _detect_env_info(device, minwm_dir)
    print(f"[INFO] Profiling 启动: mode={run_mode}, device={device}, backend={env_info['active_attention_backend']}", flush=True)

    report: dict[str, Any] = {
        "mode": run_mode,
        "dry_run_cpu": bool(args.dry_run_cpu),
        "env": env_info,
    }

    if run_mode in ("infer", "all"):
        report["infer"] = run_infer_profiling(args=args, device=device, dtype=dtype)

    if run_mode in ("train", "all"):
        report["train"] = run_train_profiling(args=args, device=device, dtype=dtype)

    json_path = local_out / "profile_report.json"
    md_path = local_out / "profile_summary.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(_render_markdown_summary(report), encoding="utf-8")
    print(f"[INFO] 已导出报告:\n  - {json_path}\n  - {md_path}", flush=True)

    _sync_lightweight_outputs(local_out, Path(args.drive_out) if args.drive_out else None)
    _maybe_unassign_colab(args.auto_unassign)


if __name__ == "__main__":
    main()
