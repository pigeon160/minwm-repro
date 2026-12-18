#!/usr/bin/env python3
"""Phase 5 只读标准评测统一入口（Wan2.1-1.3B Action2V）。

硬红线约束:
1. 严禁修改 ./minWM/，仅通过只读路径导入真实模块。
2. 权重仅允许落盘 Colab 临时盘 (/content/checkpoints)，严禁写入 Google Drive。
3. 运行前自动校验 repro_work/eval/harness.sha256（若存在），确保 eval_suite.json、
   run_eval.py 及评测依赖模块未被篡改；任何不匹配立即报错终止。
4. 复用 Phase 4 已验证的 L4 显存管理铁律：
   - T5 (umt5-xxl) 一次性编码完 4 条考题后立即移回 CPU；
   - DiT 推理期间 VAE 保持在 CPU；
   - DiT 推理完成后先释放双套 KV Cache 并将 DiT 移回 CPU，再以 --vae-chunk-frames 4
     执行严格数学等价的 3D VAE 分块流式解码（cached_decode）。
5. 为后续 Phase 6 预留干净的 --variant / --variant-plugin 路由，在不改动 ./minWM/ 与
   本锁定文件的前提下支持实验分支接入与自动 A/B 对比。
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import shutil
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw


# ---------------------------------------------------------------------------
# 路径护栏、锁文件校验与通用工具
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
REPRO_WORK_DIR = SCRIPT_DIR.parent
WORKSPACE_ROOT = REPRO_WORK_DIR.parent
DEFAULT_MANIFEST_PATH = SCRIPT_DIR / "harness.sha256"

ACTION_LABELS: dict[str, str] = {
    "INIT": "INIT",
    "w": "w(FWD)",
    "s": "s(BACK)",
    "a": "a(LEFT)",
    "d": "d(RIGHT)",
    "u": "u(UP)",
    "dn": "dn(DOWN)",
    "j": "j(YAW-L)",
    "l": "l(YAW-R)",
    "i": "i(PITCH-U)",
    "k": "k(PITCH-D)",
}


def _assert_not_drive_path(path: Path, label: str) -> None:
    s = str(path.resolve())
    if "/drive/" in s or "/MyDrive/" in s or "/Shareddrives/" in s:
        raise ValueError(f"[ERROR] 违反 Colab 铁律：{label} ({s}) 严禁指向 Google Drive！")


def _ensure_import_paths(minwm_dir: Path) -> None:
    if not (minwm_dir / "minwm").is_dir():
        raise FileNotFoundError(f"未找到上游 minWM 包目录: {minwm_dir}")
    for p in (minwm_dir.resolve(), SCRIPT_DIR, REPRO_WORK_DIR / "colab"):
        ps = str(p)
        if ps not in sys.path:
            sys.path.insert(0, ps)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_harness_lock(suite_path: Path, manifest_path: Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    """运行前自动校验 harness.sha256（若存在），发现任何篡改立即报错终止。"""
    if not manifest_path.is_file():
        return {
            "status": "unlocked",
            "manifest_path": str(manifest_path),
            "verified_files": {},
            "note": "未检测到 harness.sha256，跳过自动哈希锁校验（定稿后请运行 lock_harness.sh --write）。",
        }

    verified: dict[str, str] = {}
    mismatches: list[str] = []
    manifest_text = manifest_path.read_text(encoding="utf-8")
    for raw_line in manifest_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise RuntimeError(f"[ERROR] 无法解析锁文件行: {raw_line}")
        expected_hash, rel_path = parts[0].strip(), parts[1].strip()
        target = (WORKSPACE_ROOT / rel_path).resolve()
        if not target.is_file():
            mismatches.append(f"{rel_path}: 文件缺失")
            continue
        actual_hash = _sha256_file(target)
        if actual_hash != expected_hash:
            mismatches.append(f"{rel_path}: expected={expected_hash[:12]}.. actual={actual_hash[:12]}..")
        else:
            verified[rel_path] = actual_hash

    required_entries = {
        "repro_work/eval/eval_suite.json",
        "repro_work/eval/run_eval.py",
    }
    missing_req = sorted(required_entries - set(verified.keys()))
    if missing_req:
        mismatches.append(f"锁清单缺少核心受保护文件: {missing_req}")

    # 确保传入的 --suite 与锁定的 eval_suite.json 哈希一致
    locked_suite_hash = verified.get("repro_work/eval/eval_suite.json")
    if locked_suite_hash is not None:
        if not suite_path.is_file():
            mismatches.append(f"--suite 文件不存在: {suite_path}")
        else:
            actual_suite_hash = _sha256_file(suite_path.resolve())
            if actual_suite_hash != locked_suite_hash:
                mismatches.append(
                    f"--suite ({suite_path}) 哈希与锁定 eval_suite.json 不一致 "
                    f"(expected={locked_suite_hash[:12]}.. actual={actual_suite_hash[:12]}..)"
                )

    if mismatches:
        raise RuntimeError(
            "[ERROR] Phase 5 评测锁校验失败，拒绝继续运行（严禁篡改只读评测脚手架）：\n  - "
            + "\n  - ".join(mismatches)
        )

    return {
        "status": "verified",
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256_file(manifest_path),
        "verified_files": verified,
    }


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
        "active_attention_backend": backend,
        "minwm_dir": str(minwm_dir.resolve()),
    }


# ---------------------------------------------------------------------------
# Phase 6 预留 Variant Hook 路由（不修改 ./minWM/ 与本锁定脚本）
# ---------------------------------------------------------------------------


@dataclass
class VariantHooks:
    """为 Phase 6 实验分支预留的非侵入式推理钩子集合（baseline 全部为空操作）。"""

    name: str = "baseline"
    description: str = "官方未改动 Wan2.1-1.3B Action2V (stage3_ar_dmd) 锁死基线"
    on_model_loaded: Callable[[nn.Module, dict[str, Any]], None] | None = None
    on_cache_init: Callable[[dict[str, Any], nn.Module, dict[str, Any]], None] | None = None
    on_before_block: Callable[[int, dict[str, Any], dict[str, Any], nn.Module], None] | None = None
    on_after_block: Callable[[int, torch.Tensor, dict[str, Any], dict[str, Any], nn.Module], None] | None = None


def _resolve_variant_hooks(variant_name: str, plugin_path: Path | None) -> VariantHooks:
    if variant_name == "baseline":
        if plugin_path is not None:
            raise ValueError("[ERROR] --variant baseline 为官方锁死基线，禁止挂载 --variant-plugin！")
        return VariantHooks()

    if plugin_path is None:
        raise ValueError(
            f"[ERROR] 未知评测变体 --variant={variant_name}。"
            "若在 Phase 6 评测实验改进分支，请通过 --variant-plugin <path/to/plugin.py> 提供 "
            "build_variant_hooks(variant_name) 钩子模块（严禁直接修改锁定的 run_eval.py）。"
        )

    resolved = plugin_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"[ERROR] 未找到 --variant-plugin 文件: {resolved}")

    spec = importlib.util.spec_from_file_location("phase6_variant_plugin", str(resolved))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"[ERROR] 无法加载变体插件模块: {resolved}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    builder = getattr(mod, "build_variant_hooks", None)
    if not callable(builder):
        raise RuntimeError(f"[ERROR] 插件 {resolved} 必须导出可调用函数 build_variant_hooks(variant_name)")

    hooks = builder(variant_name)
    if isinstance(hooks, VariantHooks):
        return hooks
    if isinstance(hooks, dict):
        return VariantHooks(
            name=str(hooks.get("name", variant_name)),
            description=str(hooks.get("description", f"Plugin variant from {resolved.name}")),
            on_model_loaded=hooks.get("on_model_loaded"),
            on_cache_init=hooks.get("on_cache_init"),
            on_before_block=hooks.get("on_before_block"),
            on_after_block=hooks.get("on_after_block"),
        )
    raise TypeError(f"[ERROR] build_variant_hooks 返回类型不受支持: {type(hooks)}")


# ---------------------------------------------------------------------------
# 考题解析与权重加载
# ---------------------------------------------------------------------------


def _expand_trajectory_actions(traj_str: str) -> list[str]:
    actions = ["INIT"]
    for raw_seg in traj_str.strip().split(","):
        seg = raw_seg.strip()
        if not seg:
            continue
        key, count_s = seg.split("*")
        actions.extend([key.strip()] * int(count_s.strip()))
    return actions


def _load_eval_suite(suite_path: Path) -> dict[str, Any]:
    if not suite_path.is_file():
        raise FileNotFoundError(f"未找到评测考题文件: {suite_path}")
    with open(suite_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "cases" not in data or not isinstance(data["cases"], list) or not data["cases"]:
        raise ValueError(f"eval_suite.json 缺少有效的 cases 列表: {suite_path}")
    return data


def _download_checkpoints(ckpt_dir: Path, skip_download: bool) -> tuple[Path, Path]:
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


def _verify_prope_o_loaded(model: nn.Module) -> dict[str, Any]:
    prope_params = [
        (name, p)
        for name, p in model.named_parameters()
        if ".self_attn.prope_o." in name
    ]
    norms = [float(p.detach().float().norm().item()) for _, p in prope_params]
    nonzero_cnt = sum(1 for n in norms if n > 0.0)
    finite_all = all(bool(torch.isfinite(p).all().item()) for _, p in prope_params)
    expected = len(getattr(model, "blocks", [])) * 2
    return {
        "expected_count": expected,
        "found_count": len(prope_params),
        "nonzero_count": nonzero_cnt,
        "all_covered_nonzero": (len(prope_params) == expected and nonzero_cnt == expected and finite_all),
        "all_finite": finite_all,
        "min_l2_norm": round(min(norms), 6) if norms else 0.0,
        "max_l2_norm": round(max(norms), 6) if norms else 0.0,
    }


class _ToyVAEWrapper:
    def __init__(self, z_dim: int = 16, device: torch.device = torch.device("cpu"), dtype: torch.dtype = torch.float32):
        from minwm.modeling.wan21.vae import Wan21VAE_

        self.device = device
        self.dtype = dtype
        self.mean = torch.zeros(z_dim, dtype=dtype, device=device)
        self.std = torch.ones(z_dim, dtype=dtype, device=device)
        self.scale = [self.mean, 1.0 / self.std]
        self.model = (
            Wan21VAE_(
                dim=16,
                z_dim=z_dim,
                dim_mult=[1, 1, 2, 2],
                num_res_blocks=1,
                attn_scales=[],
                temperal_downsample=[False, True, True],
                dropout=0.0,
            )
            .eval()
            .requires_grad_(False)
            .to(device=device, dtype=dtype)
        )


def _build_dry_run_components(
    device: torch.device,
    dtype: torch.dtype,
    local_attn_size: int,
    num_frame_per_block: int,
):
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
        local_attn_size=local_attn_size,
        sink_size=0,
        qk_norm=True,
        cross_attn_norm=True,
        use_prope=True,
        num_frame_per_block=num_frame_per_block,
    ).to(device=device, dtype=dtype)
    model.eval()

    with torch.no_grad():
        g = torch.Generator(device="cpu").manual_seed(2026)
        for name, p in model.named_parameters():
            if ".self_attn.prope_o.weight" in name:
                p.copy_(torch.randn(p.shape, generator=g, dtype=dtype) * 0.02)

    vae = _ToyVAEWrapper(z_dim=16, device=device, dtype=dtype)
    adapter = Wan21Adapter(causal=True, text_len=16, text_dim=32, dtype="float32")
    scheduler = FlowMatchingScheduler(
        num_train_timesteps=1000,
        shift=5.0,
        sigma_min=0.0,
        extra_one_step=True,
    )
    sampler = CMSolver(scheduler, [1000, 750, 500, 250], warp_denoising_step=True)
    return model, None, vae, adapter, sampler


def _load_real_components(
    base_dir: Path,
    stage_ckpt: Path,
    device: torch.device,
    dtype: torch.dtype,
    local_attn_size: int,
    num_frame_per_block: int,
):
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
            "num_frame_per_block": num_frame_per_block,
            "local_attn_size": local_attn_size,
            "low_cpu_mem_usage": False,
        }
    )
    load_model_weights(model, str(stage_ckpt), key="auto", prefer_ema=True, strict=True)
    model = model.to(device="cpu", dtype=dtype).eval()

    prope_audit = _verify_prope_o_loaded(model)
    if not prope_audit["all_covered_nonzero"]:
        raise RuntimeError(f"[ERROR] prope_o 权重未全部覆盖为非零有限值: {prope_audit}")

    text_encoder = (
        Wan21TextEncoder(
            checkpoint_path=str(base_dir / "models_t5_umt5-xxl-enc-bf16.pth"),
            tokenizer_path=str(base_dir / "google/umt5-xxl/"),
            text_len=512,
        )
        .to("cpu")
        .eval()
    )

    vae = Wan21VAE(
        vae_pth=str(base_dir / "Wan2.1_VAE.pth"),
        device="cpu",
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
    return model, text_encoder, vae, adapter, sampler, prope_audit


def _encode_prompts_with_offload(
    text_encoder: nn.Module | None,
    prompts_by_name: dict[str, str],
    device: torch.device,
    dtype: torch.dtype,
    dry_run_cpu: bool,
) -> tuple[dict[str, dict[str, Any]], float]:
    """一次性编码全部考题文本并立即将 umt5-xxl 卸载回 CPU。"""
    encoded: dict[str, dict[str, Any]] = {}
    if dry_run_cpu or text_encoder is None:
        for idx, name in enumerate(prompts_by_name):
            g = torch.Generator(device="cpu").manual_seed(1000 + idx)
            ctx = torch.randn((16, 32), generator=g, dtype=dtype)
            encoded[name] = {"context": [ctx]}
        return encoded, 0.0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    text_encoder.to(device)
    try:
        with torch.no_grad():
            for name, prompt in prompts_by_name.items():
                ctx_list = [c.detach().to(device="cpu", dtype=dtype) for c in text_encoder([prompt])]
                encoded[name] = {"context": ctx_list}
        t5_peak_gib = (
            round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
            if device.type == "cuda"
            else 0.0
        )
    finally:
        if device.type == "cuda":
            text_encoder.to("cpu")
            _cleanup_cuda()
    return encoded, t5_peak_gib


def _chunked_vae_decode_to_rgb_u8(
    vae: Any,
    latents_bfchw: torch.Tensor,
    device: torch.device,
    chunk_frames: int = 4,
) -> tuple[np.ndarray, float, float]:
    """使用 Wan21VAE_.cached_decode 执行分块流式 3D VAE 解码，显存峰值与总帧数无关。"""
    t0 = time.perf_counter()
    z_full = latents_bfchw.permute(0, 2, 1, 3, 4).contiguous()
    total_lat = int(z_full.shape[2])
    chunk_size = max(1, int(chunk_frames))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    vae_dtype = vae.dtype
    vae.model.to(device=device, dtype=vae_dtype)
    scale_dev = [
        s.to(device=device, dtype=vae_dtype) if isinstance(s, torch.Tensor) else s
        for s in vae.scale
    ]

    cpu_chunks: list[torch.Tensor] = []
    try:
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            vae.model.clear_cache()
            for start in range(0, total_lat, chunk_size):
                end = min(total_lat, start + chunk_size)
                z_chunk = z_full[:, :, start:end, :, :].to(device=device, dtype=vae_dtype)
                dec = vae.model.cached_decode(z_chunk, scale_dev)
                dec_cpu = ((dec.float().clamp_(-1.0, 1.0) * 0.5) + 0.5).clamp_(0.0, 1.0).cpu()
                cpu_chunks.append(dec_cpu)
                del z_chunk, dec
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            vae.model.clear_cache()
        vae_peak_gib = (
            round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
            if device.type == "cuda"
            else 0.0
        )
    finally:
        vae.model.clear_cache()
        if device.type == "cuda":
            vae.model.to("cpu")
            del scale_dev
            _cleanup_cuda()

    video_bcthw = torch.cat(cpu_chunks, dim=2)
    if not bool(torch.isfinite(video_bcthw).all().item()):
        raise RuntimeError("[ERROR] 3D VAE 分块解码输出包含 NaN/Inf！")

    frames_u8 = (
        (video_bcthw[0] * 255.0)
        .round()
        .clamp(0.0, 255.0)
        .permute(1, 2, 3, 0)
        .to(torch.uint8)
        .numpy()
    )
    elapsed_sec = round(time.perf_counter() - t0, 3)
    return frames_u8, vae_peak_gib, elapsed_sec


# ---------------------------------------------------------------------------
# HUD 叠加、单场景诊断图与 4 维总览对比图
# ---------------------------------------------------------------------------


def _annotate_frames_hud(
    frames_u8: np.ndarray,
    *,
    variant_name: str,
    case_name: str,
    actions_per_latent: list[str],
    num_latent_frames: int,
    local_attn_size: int,
    num_frame_per_block: int,
    metrics: dict[str, Any],
    seed: int,
) -> np.ndarray:
    from metrics import pixel_idx_to_latent_idx

    t_pix, h_px, w_px, _ = frames_u8.shape
    out = np.empty_like(frames_u8)
    lap_series = metrics["series"]["laplacian_var"]
    mot_series = metrics["series"]["motion_mae"]
    ev_win = metrics["eviction_shock"]["window_pixel_range"]

    top_h = min(max(18, h_px // 16), 34)
    bot_h = min(max(14, h_px // 22), 24)

    for p in range(t_pix):
        lat_i = min(num_latent_frames - 1, pixel_idx_to_latent_idx(p))
        blk_i = lat_i // num_frame_per_block
        evicted = bool(local_attn_size != -1 and (blk_i + 1) * num_frame_per_block > local_attn_size)
        in_shock_win = bool(ev_win is not None and ev_win[0] <= p <= ev_win[1])
        raw_act = actions_per_latent[lat_i] if lat_i < len(actions_per_latent) else "?"
        act_str = ACTION_LABELS.get(raw_act, raw_act)

        img = Image.fromarray(frames_u8[p], mode="RGB").convert("RGBA")
        overlay = Image.new("RGBA", (w_px, h_px), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        draw.rectangle([0, 0, w_px, top_h], fill=(10, 14, 22, 190))
        if in_shock_win:
            badge_text = "EVICT-SHOCK"
            badge_bg = (230, 110, 20, 235)
        elif evicted:
            badge_text = f"EVICT>{local_attn_size}f"
            badge_bg = (205, 42, 42, 225)
        else:
            badge_text = f"WIN<={local_attn_size}f"
            badge_bg = (34, 139, 64, 210)

        badge_w = min(w_px // 3, max(82, len(badge_text) * 7 + 12))
        draw.rectangle([w_px - badge_w - 4, 2, w_px - 4, top_h - 2], fill=badge_bg)

        top_text = (
            f"[{variant_name}] {case_name} | F:{p:03d}/{t_pix:03d} | LAT:{lat_i:02d}/{num_latent_frames:02d} "
            f"| BLK:{blk_i:02d} | ACT:{act_str}"
        )
        draw.text((6, max(2, (top_h - 10) // 2)), top_text, fill=(245, 248, 255, 255))
        draw.text((w_px - badge_w + 2, max(2, (top_h - 10) // 2)), badge_text, fill=(255, 255, 255, 255))

        if h_px >= 64:
            draw.rectangle([0, h_px - bot_h, w_px, h_px], fill=(10, 14, 22, 165))
            bot_text = f"LapVar:{lap_series[p]:.1f} | MotMAE:{mot_series[p]:.2f} | Seed:{seed}"
            draw.text((6, h_px - bot_h + max(2, (bot_h - 10) // 2)), bot_text, fill=(210, 225, 240, 255))

        comp = Image.alpha_composite(img, overlay).convert("RGB")
        out[p] = np.asarray(comp, dtype=np.uint8)

    return out


def _save_case_diagnostic_png(
    out_png: Path,
    *,
    variant_name: str,
    case_meta: dict[str, Any],
    frames_u8: np.ndarray,
    metrics: dict[str, Any],
    local_attn_size: int,
) -> str:
    from metrics import pixel_idx_to_latent_idx

    ev = metrics["eviction_shock"]
    ss = metrics["sharpness_stability"]
    rev = metrics["revisit_consistency"]
    t_pix = int(frames_u8.shape[0])

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        xs = np.arange(t_pix)
        fig = plt.figure(figsize=(14, 9.5), dpi=130)
        gs = fig.add_gridspec(3, 4, height_ratios=[1.15, 0.9, 0.9], hspace=0.38, wspace=0.18)

        if rev is not None:
            best_p = int(rev["best_perceptual_match_idx"])
            mid_p = t_pix // 2
            diff_vis = np.abs(frames_u8[0].astype(np.float32) - frames_u8[best_p].astype(np.float32)).mean(axis=-1)
            panels = [
                (frames_u8[0], "Init Ref (F=0, LAT=0)", None),
                (frames_u8[mid_p], f"Mid Rollout (F={mid_p})", None),
                (frames_u8[best_p], f"Revisit (F={best_p}, LAT={rev['revisit_latent_idx']})", None),
                (
                    diff_vis,
                    f"PSNR={rev['psnr_best_db']:.1f}dB Perc={rev['perceptual_revisit_score']:.3f}",
                    "inferno",
                ),
            ]
        else:
            idxs = sorted({0, t_pix // 3, (2 * t_pix) // 3, t_pix - 1})
            while len(idxs) < 4:
                idxs.append(t_pix - 1)
            panels = [(frames_u8[idx], f"F={idx} (LAT={pixel_idx_to_latent_idx(idx)})", None) for idx in idxs[:4]]

        for col, (img_data, title, cmap) in enumerate(panels):
            ax = fig.add_subplot(gs[0, col])
            if cmap is None:
                ax.imshow(img_data)
            else:
                ax.imshow(img_data, cmap=cmap, vmin=0, vmax=128)
            ax.set_title(title, fontsize=9)
            ax.axis("off")

        ev_win = ev["window_pixel_range"]
        ax_lap = fig.add_subplot(gs[1, :2])
        ax_lap.plot(xs, metrics["series"]["laplacian_var"], color="#1f77b4", linewidth=1.6, label="Laplacian Var")
        if ev_win is not None:
            ax_lap.axvspan(ev_win[0], ev_win[1], color="#ff7f0e", alpha=0.22, label=f"Shock Win F={ev_win[0]}..{ev_win[1]}")
            ax_lap.axvline(ev["eviction_pixel_start"], color="#d62728", linestyle="--", linewidth=1.2)
        ax_lap.set_title(
            f"Sharpness (Ret={ss['sharpness_retention_ratio']:.2f}x | EvictMinRatio={ev['lap_min_ratio_vs_pre']})",
            fontsize=10,
        )
        ax_lap.set_xlabel("Pixel Frame")
        ax_lap.set_ylabel("Laplacian Var")
        ax_lap.grid(alpha=0.25)
        ax_lap.legend(fontsize=8)

        ax_mot = fig.add_subplot(gs[1, 2:])
        ax_mot.plot(xs, metrics["series"]["motion_mae"], color="#ff7f0e", linewidth=1.6, label="Frame Diff MAE")
        if ev_win is not None:
            ax_mot.axvspan(ev_win[0], ev_win[1], color="#d62728", alpha=0.18, label=f"Peak={ev['mot_mae_peak']}")
            ax_mot.axvline(ev["eviction_pixel_start"], color="#d62728", linestyle="--", linewidth=1.2)
        ax_mot.set_title(f"Motion MAE (Mean={ss['motion_mae_mean']:.2f} | EvictSpike={ev['mot_spike_ratio_vs_pre']}x)", fontsize=10)
        ax_mot.set_xlabel("Pixel Frame")
        ax_mot.set_ylabel("MAE [0-255]")
        ax_mot.grid(alpha=0.25)
        ax_mot.legend(fontsize=8)

        ax_luma = fig.add_subplot(gs[2, :2])
        ax_luma.plot(xs, metrics["series"]["luma_mean"], color="#2ca02c", linewidth=1.6)
        if ev["eviction_pixel_start"] is not None:
            ax_luma.axvline(ev["eviction_pixel_start"], color="#d62728", linestyle="--", linewidth=1.2)
        ax_luma.set_title(f"Luminance Drift (|Δ|={ss['luma_drift_abs']:.2f})", fontsize=10)
        ax_luma.set_xlabel("Pixel Frame")
        ax_luma.grid(alpha=0.25)

        ax_sat = fig.add_subplot(gs[2, 2:])
        ax_sat.plot(xs, metrics["series"]["saturation_mean"], color="#9467bd", linewidth=1.6)
        if ev["eviction_pixel_start"] is not None:
            ax_sat.axvline(ev["eviction_pixel_start"], color="#d62728", linestyle="--", linewidth=1.2)
        ax_sat.set_title(f"Saturation Drift (|Δ|={ss['saturation_drift_abs']:.4f})", fontsize=10)
        ax_sat.set_xlabel("Pixel Frame")
        ax_sat.grid(alpha=0.25)

        fig.suptitle(f"Phase 5 Eval [{variant_name}]: {case_meta['name']} — {case_meta['title']}", fontsize=12, fontweight="bold")
        fig.savefig(str(out_png), bbox_inches="tight")
        plt.close(fig)
        return "matplotlib"
    except ImportError:
        canvas_w, canvas_h = 1280, 620
        canvas = Image.new("RGB", (canvas_w, canvas_h), (248, 250, 252))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, canvas_w, 40], fill=(24, 34, 52))
        draw.text(
            (16, 12),
            f"Phase 5 Eval (PIL): [{variant_name}] {case_meta['name']} | SharpRet={ss['sharpness_retention_ratio']:.2f}x | "
            f"EvictLapRatio={ev['lap_min_ratio_vs_pre']} | EvictMotPeak={ev['mot_mae_peak']}",
            fill=(255, 255, 255),
        )
        idxs = sorted({0, t_pix // 3, (2 * t_pix) // 3, t_pix - 1})
        while len(idxs) < 4:
            idxs.append(t_pix - 1)
        for i, idx in enumerate(idxs[:4]):
            x0 = 20 + i * 314
            im = Image.fromarray(frames_u8[idx], mode="RGB").resize((296, 180), Image.Resampling.BILINEAR)
            canvas.paste(im, (x0, 56))
            draw.text((x0 + 4, 240), f"F={idx} (LAT={pixel_idx_to_latent_idx(idx)})", fill=(30, 40, 55))
        draw.text(
            (20, 290),
            f"Eviction Window={ev['window_pixel_range']} | LapMin={ev['lap_min']} (F={ev['lap_min_frame']}) | "
            f"MotPeak={ev['mot_mae_peak']} (F={ev['mot_mae_peak_frame']}) | local_attn_size={local_attn_size}",
            fill=(40, 50, 65),
        )
        if rev is not None:
            draw.text(
                (20, 320),
                f"Revisit LAT={rev['revisit_latent_idx']}: PSNR={rev['psnr_best_db']} dB | SSIM={rev['ssim_best']} | "
                f"Perceptual={rev['perceptual_revisit_score']} (MS-SSIM={rev['ms_lowfreq_ssim']}, ShiftCos={rev['shift_tolerant_cos']})",
                fill=(40, 50, 65),
            )
        canvas.save(str(out_png))
        return "pil_fallback"


def _save_eval_overview_png(
    out_png: Path,
    report: dict[str, Any],
    baseline_report: dict[str, Any] | None = None,
) -> str:
    """绘制 4 场景 × 4 维核心指标总览对比图（支持叠加 Baseline 做 A/B 柱状对比）。"""
    cases = report["cases"]
    names = [c["case"] for c in cases]
    base_by_name = {c["case"]: c for c in baseline_report["cases"]} if baseline_report else {}

    ev_lap = [c["metrics"]["eviction_shock"]["lap_min_ratio_vs_pre"] or 0.0 for c in cases]
    ev_mot = [c["metrics"]["eviction_shock"]["mot_mae_peak"] or 0.0 for c in cases]
    sharp_ret = [c["metrics"]["sharpness_stability"]["sharpness_retention_ratio"] for c in cases]
    dit_fps = [c["metrics"]["hardware_efficiency"]["dit_steady_fps"] for c in cases]

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        xs = np.arange(len(names))
        width = 0.35 if baseline_report else 0.55
        fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), dpi=130)

        def _plot_bar(ax, vals, base_vals, title, ylabel, color):
            if baseline_report and base_vals is not None:
                ax.bar(xs - width / 2, base_vals, width, label=baseline_report.get("variant", "baseline"), color="#9aa5b1")
                ax.bar(xs + width / 2, vals, width, label=report["variant"], color=color)
                ax.legend(fontsize=8)
            else:
                ax.bar(xs, vals, width, color=color)
            ax.set_xticks(xs)
            ax.set_xticklabels(names, fontsize=9)
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", alpha=0.25)

        b_ev_lap = [base_by_name[n]["metrics"]["eviction_shock"]["lap_min_ratio_vs_pre"] or 0.0 for n in names] if baseline_report else None
        b_ev_mot = [base_by_name[n]["metrics"]["eviction_shock"]["mot_mae_peak"] or 0.0 for n in names] if baseline_report else None
        b_sharp = [base_by_name[n]["metrics"]["sharpness_stability"]["sharpness_retention_ratio"] for n in names] if baseline_report else None
        b_fps = [base_by_name[n]["metrics"]["hardware_efficiency"]["dit_steady_fps"] for n in names] if baseline_report else None

        _plot_bar(axes[0, 0], ev_lap, b_ev_lap, "Dim 1a: Eviction Lap Min Ratio (Higher Better)", "Ratio vs Pre", "#1f77b4")
        _plot_bar(axes[0, 1], ev_mot, b_ev_mot, "Dim 1b: Eviction Motion MAE Peak (Lower Better)", "MAE [0-255]", "#d62728")
        _plot_bar(axes[1, 0], sharp_ret, b_sharp, "Dim 2: Sharpness Retention Ratio (Higher Better)", "Late / Early", "#2ca02c")
        _plot_bar(axes[1, 1], dit_fps, b_fps, "Dim 4: Steady DiT FPS (Higher Better)", "Pixel FPS", "#9467bd")

        fig.suptitle(f"Phase 5 Standard Eval Overview — Variant: {report['variant']}", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(str(out_png), bbox_inches="tight")
        plt.close(fig)
        return "matplotlib"
    except ImportError:
        canvas = Image.new("RGB", (960, 320), (248, 250, 252))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, 960, 40], fill=(24, 34, 52))
        draw.text((16, 12), f"Phase 5 Eval Overview (PIL): variant={report['variant']}", fill=(255, 255, 255))
        y = 60
        for c in cases:
            ev = c["metrics"]["eviction_shock"]
            ss = c["metrics"]["sharpness_stability"]
            hw = c["metrics"]["hardware_efficiency"]
            rev = c["metrics"]["revisit_consistency"]
            rev_s = f"Perc={rev['perceptual_revisit_score']:.3f} PSNR={rev['psnr_best_db']:.1f}dB" if rev else "N/A"
            line = (
                f"{c['case']:18s} | EvictLap={ev['lap_min_ratio_vs_pre']} | EvictMot={ev['mot_mae_peak']} | "
                f"SharpRet={ss['sharpness_retention_ratio']:.2f}x | Revisit={rev_s} | FPS={hw['dit_steady_fps']:.2f}"
            )
            draw.text((20, y), line, fill=(30, 40, 55))
            y += 48
        canvas.save(str(out_png))
        return "pil_fallback"


# ---------------------------------------------------------------------------
# 单条考题推理执行流
# ---------------------------------------------------------------------------


def _run_single_case(
    *,
    case_meta: dict[str, Any],
    suite_defaults: dict[str, Any],
    model: nn.Module,
    vae: Any,
    adapter: Any,
    sampler: Any,
    hooks: VariantHooks,
    cond_cpu: dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
    latent_h: int,
    latent_w: int,
    vae_chunk_frames: int,
    fps: int,
    output_dir: Path,
    dry_run_cpu: bool,
) -> dict[str, Any]:
    from metrics import compute_case_metrics
    from minwm.processors.camera import make_camera_tensors
    from video_io import write_video_rgb_uint8

    case_name = str(case_meta["name"])
    seed = int(case_meta.get("seed", suite_defaults.get("seed", 42)))
    if dry_run_cpu:
        dry_cfg = case_meta["dry_run"]
        num_frames = int(dry_cfg["num_frames"])
        traj_str = str(dry_cfg["trajectory"])
        revisit_lat_idx = dry_cfg.get("revisit_latent_idx")
    else:
        num_frames = int(case_meta["num_frames"])
        traj_str = str(case_meta["trajectory"])
        revisit_lat_idx = case_meta.get("revisit_latent_idx")

    evict_offset_raw = suite_defaults.get("eviction_window_pixel_offset", [0, 5])
    evict_offset = (int(evict_offset_raw[0]), int(evict_offset_raw[1]))

    num_frame_per_block = int(getattr(model, "num_frame_per_block", 4))
    local_attn_size = int(getattr(model, "local_attn_size", -1))
    if num_frames % num_frame_per_block != 0:
        raise ValueError(f"num_frames={num_frames} 必须能被 num_frame_per_block={num_frame_per_block} 整除")

    actions_per_latent = _expand_trajectory_actions(traj_str)
    if len(actions_per_latent) != num_frames:
        raise ValueError(f"考题 {case_name} 轨迹长度 {len(actions_per_latent)} 与 num_frames={num_frames} 不匹配: {traj_str}")

    viewmats, ks = make_camera_tensors(traj_str, device=device, dtype=dtype)
    pose_closure_err = None
    if revisit_lat_idx is not None:
        vm0 = viewmats[0, 0].detach().float().cpu().numpy()
        vm_rev = viewmats[0, int(revisit_lat_idx)].detach().float().cpu().numpy()
        pose_closure_err = float(np.max(np.abs(vm0 - vm_rev)))

    _set_seed(seed)
    patch_h, patch_w = model.patch_size[1], model.patch_size[2]
    frame_seqlen = (latent_h // patch_h) * (latent_w // patch_w)
    seq_len = num_frames * frame_seqlen
    num_blocks = num_frames // num_frame_per_block

    if device.type == "cuda":
        vae.model.to("cpu")
        _cleanup_cuda()
        model.to(device)
        torch.cuda.reset_peak_memory_stats(device)

    cond = {"context": [c.to(device=device, dtype=dtype) for c in cond_cpu["context"]]}
    noise = torch.randn((1, num_frames, 16, latent_h, latent_w), device=device, dtype=dtype)

    t_dit0 = time.perf_counter()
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
    if hooks.on_cache_init is not None:
        hooks.on_cache_init(
            cache,
            model,
            {
                "case_name": case_name,
                "num_frames": num_frames,
                "frame_seqlen": frame_seqlen,
                "local_attn_size": local_attn_size,
            },
        )

    output_latents = torch.zeros_like(noise)
    block_timings: list[dict[str, Any]] = []
    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=dtype)
        if device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
        else nullcontext()
    )

    with torch.no_grad(), autocast_ctx:
        for block_idx in range(num_blocks):
            tb0 = time.perf_counter()
            f_start = block_idx * num_frame_per_block
            f_end = f_start + num_frame_per_block
            frame_slice = slice(f_start, f_end)
            vm_chunk = viewmats[:, frame_slice]
            ks_chunk = ks[:, frame_slice]
            meta = {
                "case_name": case_name,
                "block_idx": block_idx,
                "f_start": f_start,
                "f_end": f_end,
                "frame_seqlen": frame_seqlen,
                "seq_len": seq_len,
                "current_start": f_start * frame_seqlen,
                "context_noise": 0,
            }

            if hooks.on_before_block is not None:
                hooks.on_before_block(block_idx, cache, meta, model)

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

            clean = sampler.step(
                forward=_forward,
                noise=noise[:, frame_slice],
                batch_size=1,
                num_frames=num_frame_per_block,
                device=device,
            )
            output_latents[:, frame_slice] = clean

            adapter.rollout_refresh_cache(
                model,
                clean_block=clean,
                cache=cache,
                cond=cond,
                meta=meta,
                viewmats=vm_chunk,
                Ks=ks_chunk,
            )
            if hooks.on_after_block is not None:
                hooks.on_after_block(block_idx, clean, cache, meta, model)

            if device.type == "cuda":
                torch.cuda.synchronize()
            block_timings.append(
                {
                    "block_idx": block_idx,
                    "frames": [f_start, f_end],
                    "eviction_active": bool(local_attn_size != -1 and f_end > local_attn_size),
                    "elapsed_ms": round((time.perf_counter() - tb0) * 1000.0, 2),
                }
            )

    dit_elapsed_sec = round(time.perf_counter() - t_dit0, 3)
    dit_peak_gib = (
        round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
        if device.type == "cuda"
        else 0.0
    )

    if not bool(torch.isfinite(output_latents.float()).all().item()):
        raise RuntimeError(f"[ERROR] 考题 {case_name} 生成的 latent 包含 NaN/Inf！")

    latents_cpu = output_latents.detach().cpu()

    # 释放双套 KV Cache 并将 DiT 卸载回 CPU，为 3D VAE 分块解码腾出全部显存
    del cache, output_latents, noise, cond, viewmats, ks
    if device.type == "cuda":
        model.to("cpu")
        _cleanup_cuda()

    frames_u8, vae_peak_gib, vae_elapsed_sec = _chunked_vae_decode_to_rgb_u8(
        vae,
        latents_cpu,
        device=device,
        chunk_frames=vae_chunk_frames,
    )

    metrics = compute_case_metrics(
        frames_u8,
        local_attn_size=local_attn_size,
        num_frame_per_block=num_frame_per_block,
        revisit_latent_idx=revisit_lat_idx,
        pose_closure_err=pose_closure_err,
        block_timings=block_timings,
        dit_elapsed_sec=dit_elapsed_sec,
        dit_peak_mem_gib=dit_peak_gib,
        vae_elapsed_sec=vae_elapsed_sec,
        vae_peak_mem_gib=vae_peak_gib,
        eviction_window_offset=evict_offset,
    )

    annotated = _annotate_frames_hud(
        frames_u8,
        variant_name=hooks.name,
        case_name=case_name,
        actions_per_latent=actions_per_latent,
        num_latent_frames=num_frames,
        local_attn_size=local_attn_size,
        num_frame_per_block=num_frame_per_block,
        metrics=metrics,
        seed=seed,
    )
    mp4_path = output_dir / f"{case_name}_hud.mp4"
    try:
        video_backend = write_video_rgb_uint8(annotated, mp4_path, fps=fps)
        hud_video_name = mp4_path.name
    except RuntimeError as exc:
        if not dry_run_cpu:
            raise
        # 仅在纯 CPU 缩微冒烟且本地无任何 mp4 编码器时，显式改用 Pillow 写出动画 GIF 预览（GPU 实跑严禁回退）
        gif_path = output_dir / f"{case_name}_hud.gif"
        pil_frames = [Image.fromarray(fr, mode="RGB") for fr in annotated]
        pil_frames[0].save(
            str(gif_path),
            save_all=True,
            append_images=pil_frames[1:],
            duration=max(20, int(round(1000.0 / max(1, fps)))),
            loop=0,
        )
        if not gif_path.is_file() or gif_path.stat().st_size <= 0:
            raise RuntimeError(f"[ERROR] Pillow GIF 预览写出失败: {gif_path}") from exc
        video_backend = "pil_gif_dry_run_only"
        hud_video_name = gif_path.name
        print(
            f"[WARN] --dry-run-cpu 本地无 mp4 编码器，已显式改用 Pillow 导出动画预览: {gif_path.name}",
            flush=True,
        )

    png_path = output_dir / f"{case_name}_diagnostic.png"
    plot_backend = _save_case_diagnostic_png(
        png_path,
        variant_name=hooks.name,
        case_meta=case_meta,
        frames_u8=frames_u8,
        metrics=metrics,
        local_attn_size=local_attn_size,
    )

    ev = metrics["eviction_shock"]
    ss = metrics["sharpness_stability"]
    hw = metrics["hardware_efficiency"]
    print(
        f"[INFO] 考题 {case_name} 完成 | lat={num_frames}f pix={frames_u8.shape[0]}f "
        f"| EvictLapRatio={ev['lap_min_ratio_vs_pre']} EvictMotPeak={ev['mot_mae_peak']} "
        f"| SharpRet={ss['sharpness_retention_ratio']:.2f}x "
        f"| SteadyFPS={hw['dit_steady_fps']:.2f} DiT={hw['dit_peak_mem_gib']}GiB VAE={hw['vae_elapsed_sec']}s",
        flush=True,
    )

    return {
        "case": case_name,
        "title": case_meta["title"],
        "prompt": case_meta["prompt"],
        "trajectory": traj_str,
        "num_latent_frames": num_frames,
        "seed": seed,
        "local_attn_size": local_attn_size,
        "num_frame_per_block": num_frame_per_block,
        "vae_chunk_frames": vae_chunk_frames,
        "video_encode_backend": video_backend,
        "plot_backend": plot_backend,
        "hud_mp4": hud_video_name,
        "diagnostic_png": png_path.name,
        "block_timings": block_timings,
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# Markdown 汇总报告、Drive 同步与释放实例
# ---------------------------------------------------------------------------


def _render_eval_summary_md(report: dict[str, Any]) -> str:
    env = report["environment"]
    agg = report["aggregate"]
    lock_info = report["harness_lock"]
    d1 = agg["dim1_eviction_shock"]
    d2 = agg["dim2_sharpness_stability"]
    d3 = agg["dim3_revisit_consistency"]
    d4 = agg["dim4_hardware_efficiency"]

    lines = [
        f"# Phase 5 标准只读评测报告（Variant: `{report['variant']}`）",
        "",
        f"- **采样时间 (UTC)**：`{env['timestamp_utc']}`",
        f"- **运行模式**：`{'dry_run_cpu' if report['dry_run_cpu'] else 'gpu_real_1.3b'}` | **变体**：`{report['variant']}`（{report['variant_description']}）",
        f"- **硬件 / 注意力后端**：`{env['gpu_name']}`（`{env['gpu_memory_gib']} GiB`） / `{env['active_attention_backend']}`",
        f"- **考题套件**：`{report['suite_name']}` | **哈希锁状态**：`{lock_info['status']}`",
        f"- **显存保护配置**：T5 编完即卸载回 CPU（峰值 `{d4['t5_peak_mem_gib']} GiB`）；3D VAE `--vae-chunk-frames {report['vae_chunk_frames']}`（峰值 `{d4['vae_peak_mem_gib_max']} GiB`）",
        "",
        "## 4 维核心看板汇总",
        "",
        "| 维度 | 关键指标 | 汇总实测值 |",
        "| --- | --- | --- |",
        f"| **① 驱逐边界冲击** | 锐度谷值比（均值 / 最差） / 突变 MAE 峰值（均值 / 最差） | `{d1['lap_min_ratio_vs_pre_mean']}` / `{d1['lap_min_ratio_vs_pre_worst']}` \\| `{d1['mot_mae_peak_mean']}` / `{d1['mot_mae_peak_worst']}` |",
        f"| **② 清晰度保持率** | 保持率（均值 / 最差） / 锐度跌破 60% 总帧数 | **`{d2['sharpness_retention_mean']}x`** / `{d2['sharpness_retention_worst']}x` \\| `{d2['total_blur_drop_frames']}` 帧 |",
        f"| **③ 重访一致性** | 像素 PSNR / SSIM \\| 抗错位感知综合分（MS-SSIM / 平移余弦） | `{d3['psnr_best_db_mean']} dB` / `{d3['ssim_best_mean']}` \\| **`{d3['perceptual_revisit_score_mean']}`** (`{d3['ms_lowfreq_ssim_mean']}` / `{d3['shift_tolerant_cos_mean']}`) |",
        f"| **④ 硬件效率** | 稳态 DiT FPS（均值） / DiT 峰值显存 / VAE 平均耗时 | **`{d4['dit_steady_fps_mean']} fps`** / `{d4['dit_peak_mem_gib_max']} GiB` / `{d4['vae_elapsed_sec_mean']}s` |",
        "",
        "## 逐考题 4 维明细表",
        "",
        "| 考题 | 驱逐窗口 / 锐度谷值比 / 突变 MAE 峰值 | 清晰度保持率 / 骤糊帧 | 重访 PSNR/SSIM \\| 感知分 | 稳态 DiT FPS / DiT显存 / VAE耗时 |",
        "| --- | --- | --- | --- | --- |",
    ]

    for c in report["cases"]:
        ev = c["metrics"]["eviction_shock"]
        ss = c["metrics"]["sharpness_stability"]
        rev = c["metrics"]["revisit_consistency"]
        hw = c["metrics"]["hardware_efficiency"]
        win_s = f"F={ev['window_pixel_range'][0]}~{ev['window_pixel_range'][1]}" if ev["window_pixel_range"] else "N/A"
        ev_s = f"`{win_s}` / `{ev['lap_min_ratio_vs_pre']}` / `{ev['mot_mae_peak']}`"
        sh_s = f"**`{ss['sharpness_retention_ratio']:.2f}x`** / `{ss['blur_drop_frame_count']}f`"
        if rev is not None:
            rev_s = f"`{rev['psnr_best_db']:.2f}dB` / `{rev['ssim_best']:.3f}` \\| **`{rev['perceptual_revisit_score']:.3f}`**"
        else:
            rev_s = "—"
        hw_s = f"`{hw['dit_steady_fps']:.2f} fps` / `{hw['dit_peak_mem_gib']} GiB` / `{hw['vae_elapsed_sec']}s`"
        lines.append(f"| `{c['case']}` | {ev_s} | {sh_s} | {rev_s} | {hw_s} |")

    ab = report.get("ab_comparison")
    if ab is not None:
        dl = ab["deltas"]
        gt = ab["gates"]
        lines.extend(
            [
                "",
                f"## A/B 对比（`{ab['current_variant']}` vs `{ab['baseline_variant']}`）",
                "",
                f"- **硬门禁**：无黑帧/过曝=`{gt['hard_failure_free']}` | 硬件预算达标=`{gt['hardware_budget_ok']}`",
                f"- **驱逐锐度谷值比 Δ**：`{dl['eviction_lap_min_ratio_mean_delta']}` | **驱逐突变 MAE Δ**：`{dl['eviction_mot_peak_mean_delta']}`",
                f"- **清晰度保持率 Δ**：`{dl['sharpness_retention_mean_delta']}`",
                f"- **重访 PSNR Δ**：`{dl['revisit_psnr_mean_delta_db']} dB` | **重访感知综合分 Δ**：`{dl['revisit_perceptual_score_delta']}`",
                f"- **稳态 DiT FPS 变化**：`{dl['dit_steady_fps_pct']}%` | **DiT 峰值显存 Δ**：`{dl['dit_peak_mem_gib_delta']} GiB`",
            ]
        )

    lines.extend(
        [
            "",
            "## 产物清单",
            "",
            "- 轻量结构化报告：`eval_report.json`、`eval_summary.md`（可归档至 `repro_work/reports/phase5/`）。",
            "- 可视化与样片（仅同步至 `--drive-out`，不提交 Git）：`eval_overview.png`、`<case>_hud.mp4`、`<case>_diagnostic.png`。",
            "",
        ]
    )
    return "\n".join(lines)


def _sync_outputs(local_out: Path, drive_out: Path | None, variant_name: str) -> None:
    if drive_out is None:
        return
    dst = drive_out if drive_out.name == variant_name else (drive_out / variant_name)
    dst.mkdir(parents=True, exist_ok=True)
    for item in local_out.iterdir():
        if item.is_file() and item.suffix in {".mp4", ".png", ".json", ".md", ".log", ".txt"}:
            shutil.copy2(item, dst / item.name)
    print(f"[INFO] 已同步 Phase 5 评测产物至 Google Drive: {dst}", flush=True)


def _maybe_unassign(enabled: bool) -> None:
    if not enabled:
        return
    print("[INFO] --auto-unassign 已启用，正在释放 Colab GPU 实例...", flush=True)
    try:
        from google.colab import runtime  # type: ignore

        runtime.unassign()
    except Exception as exc:
        print(f"[WARN] runtime.unassign() 调用失败（可能不在 Colab 环境中）: {exc}", flush=True)


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wan2.1-1.3B Phase 5 只读标准评测统一入口")
    p.add_argument("--variant", type=str, default="baseline", help="评测变体名称（默认 baseline；Phase 6 可配合 --variant-plugin 扩展）")
    p.add_argument("--variant-plugin", type=Path, default=None, help="Phase 6 实验分支钩子插件脚本路径（baseline 模式下禁止传入）")
    p.add_argument("--suite", type=Path, default=SCRIPT_DIR / "eval_suite.json", help="锁定评测考题 JSON 路径")
    p.add_argument("--minwm-dir", type=Path, default=Path("./minWM"), help="只读上游 minWM 仓库路径")
    p.add_argument("--ckpt-dir", type=Path, default=Path("/content/checkpoints"), help="Colab 临时盘权重目录（严禁指向 Drive）")
    p.add_argument("--output-dir", type=Path, default=Path("/content/repro_outputs/phase5_eval"), help="本地产物输出目录")
    p.add_argument("--drive-out", type=Path, default=None, help="Google Drive 产物同步目录（样片/总览图/报告）")
    p.add_argument("--baseline-report", type=Path, default=None, help="可选：已有 baseline eval_report.json，用于自动生成 A/B 对比")
    p.add_argument("--vae-chunk-frames", type=int, default=4, help="3D VAE 分块流式解码每次处理的 latent 帧数（默认 4）")
    p.add_argument("--skip-download", action="store_true", help="跳过 HuggingFace 权重下载")
    p.add_argument("--dry-run-cpu", action="store_true", help="纯 CPU 缩微全流程冒烟测试（不下载真实权重）")
    p.add_argument("--auto-unassign", action="store_true", help="完成后自动释放 Colab 实例")
    return p.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)

    args = parse_args()
    exit_code = 0

    try:
        # 1) 运行前自动校验锁文件哈希（若 harness.sha256 存在）
        lock_info = _verify_harness_lock(args.suite)
        print(f"[INFO] 评测锁状态: {lock_info['status']}", flush=True)

        # 2) 校验变体路由与路径护栏
        hooks = _resolve_variant_hooks(args.variant, args.variant_plugin)
        if not args.dry_run_cpu:
            _assert_not_drive_path(args.ckpt_dir, "--ckpt-dir")
        _ensure_import_paths(args.minwm_dir)

        from metrics import compute_ab_comparison, compute_suite_aggregate

        suite = _load_eval_suite(args.suite)
        suite_defaults = suite["dry_run_defaults"] if args.dry_run_cpu else suite["defaults"]
        fps = int(suite_defaults.get("fps", 16))
        local_attn_size = int(suite_defaults.get("local_attn_size", 8 if args.dry_run_cpu else 20))
        num_frame_per_block = int(suite_defaults.get("num_frame_per_block", 4))
        latent_h = int(suite_defaults.get("latent_h", 8 if args.dry_run_cpu else 60))
        latent_w = int(suite_defaults.get("latent_w", 12 if args.dry_run_cpu else 104))

        if args.dry_run_cpu:
            if hasattr(torch, "_dynamo"):
                torch._dynamo.config.disable = True
            device = torch.device("cpu")
            dtype = torch.float32
            if args.output_dir == Path("/content/repro_outputs/phase5_eval"):
                args.output_dir = Path("/tmp/phase5_eval_dry_run")
        else:
            if not torch.cuda.is_available():
                raise RuntimeError("[ERROR] 未检测到 CUDA GPU，拒绝静默回退至 CPU！（本地冒烟请显式传 --dry-run-cpu）")
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("[ERROR] 当前 GPU 不支持 bfloat16，拒绝静默降级至 fp32！")
            device = torch.device("cuda:0")
            dtype = torch.bfloat16

        env_info = _detect_env_info(device, args.minwm_dir)
        print(f"[INFO] 环境信息: {json.dumps(env_info, ensure_ascii=False)}", flush=True)
        if env_info["active_attention_backend"] == "sdpa_fallback":
            print("[WARN] 当前无 flash-attn 预编译包，已显式回退至 PyTorch 原生 SDPA。", flush=True)

        args.output_dir.mkdir(parents=True, exist_ok=True)

        prope_audit: dict[str, Any] | None = None
        if args.dry_run_cpu:
            model, text_encoder, vae, adapter, sampler = _build_dry_run_components(
                device, dtype, local_attn_size=local_attn_size, num_frame_per_block=num_frame_per_block
            )
        else:
            base_dir, stage_ckpt = _download_checkpoints(args.ckpt_dir, args.skip_download)
            model, text_encoder, vae, adapter, sampler, prope_audit = _load_real_components(
                base_dir,
                stage_ckpt,
                device,
                dtype,
                local_attn_size=local_attn_size,
                num_frame_per_block=num_frame_per_block,
            )
            print(f"[INFO] PRoPE (prope_o) 权重校验通过: {json.dumps(prope_audit, ensure_ascii=False)}", flush=True)

        if hooks.on_model_loaded is not None:
            hooks.on_model_loaded(model, env_info)

        # 一次性编码全部考题文本并立即将 T5 卸载回 CPU
        prompts_map = {str(c["name"]): str(c["prompt"]) for c in suite["cases"]}
        encoded_conds, t5_peak_gib = _encode_prompts_with_offload(
            text_encoder, prompts_map, device=device, dtype=dtype, dry_run_cpu=args.dry_run_cpu
        )
        print(f"[INFO] 全部 {len(prompts_map)} 条考题文本编码完成，T5 峰值显存={t5_peak_gib} GiB（已卸载回 CPU）", flush=True)

        case_results: list[dict[str, Any]] = []
        for case_meta in suite["cases"]:
            cname = str(case_meta["name"])
            print(f"\n[INFO] ===== 开始评测考题: {cname} ({case_meta['title']}) =====", flush=True)
            res = _run_single_case(
                case_meta=case_meta,
                suite_defaults=suite_defaults,
                model=model,
                vae=vae,
                adapter=adapter,
                sampler=sampler,
                hooks=hooks,
                cond_cpu=encoded_conds[cname],
                device=device,
                dtype=dtype,
                latent_h=latent_h,
                latent_w=latent_w,
                vae_chunk_frames=args.vae_chunk_frames,
                fps=fps,
                output_dir=args.output_dir,
                dry_run_cpu=args.dry_run_cpu,
            )
            case_results.append(res)

        aggregate = compute_suite_aggregate(case_results, t5_peak_mem_gib=t5_peak_gib)

        report: dict[str, Any] = {
            "schema_version": "1.0",
            "suite_name": suite["suite_name"],
            "variant": hooks.name,
            "variant_description": hooks.description,
            "dry_run_cpu": bool(args.dry_run_cpu),
            "fps": fps,
            "vae_chunk_frames": args.vae_chunk_frames,
            "harness_lock": lock_info,
            "environment": env_info,
            "prope_o_audit": prope_audit,
            "aggregate": aggregate,
            "cases": case_results,
        }

        baseline_report: dict[str, Any] | None = None
        if args.baseline_report is not None:
            with open(args.baseline_report, "r", encoding="utf-8") as bf:
                baseline_report = json.load(bf)
            report["ab_comparison"] = compute_ab_comparison(report, baseline_report)

        overview_png_path = args.output_dir / "eval_overview.png"
        overview_backend = _save_eval_overview_png(overview_png_path, report, baseline_report)
        report["overview_png"] = overview_png_path.name
        report["overview_plot_backend"] = overview_backend

        report_json_path = args.output_dir / "eval_report.json"
        with open(report_json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        summary_md_path = args.output_dir / "eval_summary.md"
        summary_md_path.write_text(_render_eval_summary_md(report), encoding="utf-8")

        print(
            f"\n[INFO] Phase 5 评测完成！报告已写入:\n"
            f"  - {report_json_path}\n"
            f"  - {summary_md_path}\n"
            f"  - {overview_png_path}",
            flush=True,
        )
    except Exception:
        exit_code = 1
        raise
    finally:
        if args.output_dir.exists():
            _sync_outputs(args.output_dir, args.drive_out, args.variant)
        _maybe_unassign(args.auto_unassign)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
