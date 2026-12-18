#!/usr/bin/env python3
"""Phase 4 压力测试与翻车边界分析脚本（Wan2.1-1.3B Action2V）。

硬红线约束:
1. 严禁修改 ./minWM/，仅通过只读路径导入真实模块。
2. 权重仅允许落盘 Colab 临时盘 (/content/checkpoints)，严禁写入 Google Drive。
3. L4 (22.5 GiB) 防 OOM 硬策略:
   - T5 (umt5-xxl) 常驻 CPU，编码完毕立即卸载回 CPU；
   - DiT 推理期间 VAE 保持在 CPU；
   - DiT 生成完全部 latent 后先释放双套 KV Cache 并将 DiT 卸载回 CPU，
     再将 3D VAE 移上 GPU 执行严格数学等价的分块流式解码 (cached_decode)，
     每块解码后立即转回 CPU，避免超长序列解码击穿 L4 显存。
4. 显式记录注意力后端 (FA3/FA2/sdpa_fallback) 与视频编码后端，严禁静默降级或吞异常。
5. 支持 --dry-run-cpu：在无 GPU 环境下基于 ./minWM/ 真实 CausalWan21Model + Wan21VAE_
   缩微配置完整走通轨迹构造 -> 推理循环 -> 分块 VAE 解码 -> 客观指标计算 ->
   画面文字叠加与 video_io 写片 -> 诊断拼图 PNG 与 JSON/MD 报告生成。
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw


# ---------------------------------------------------------------------------
# 路径护栏、环境探测与通用工具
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


def _ensure_colab_dir_on_path() -> None:
    colab_dir = str(Path(__file__).resolve().parent)
    if colab_dir not in sys.path:
        sys.path.insert(0, colab_dir)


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


def _verify_prope_o_loaded(model: nn.Module) -> dict[str, Any]:
    """核验模型全部 blocks.*.self_attn.prope_o.{weight,bias} 是否均已覆盖为非零有限值。"""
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


# ---------------------------------------------------------------------------
# 4 组内置压测场景定义与轨迹解析
# ---------------------------------------------------------------------------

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


@dataclass(frozen=True)
class StressScenario:
    name: str
    title: str
    description: str
    prompt: str
    trajectory_gpu: str
    num_frames_gpu: int
    revisit_latent_idx_gpu: int | None
    trajectory_dry: str
    num_frames_dry: int
    revisit_latent_idx_dry: int | None


SCENARIOS: dict[str, StressScenario] = {
    "long_drift": StressScenario(
        name="long_drift",
        title="超长 Rollout 漂移测试 (36f 前进)",
        description="持续向前推进 36 latent 帧（141 像素帧），跨越 local_attn_size=20 滑动窗口驱逐边界，检测清晰度退化、色彩过饱和与画面僵死。",
        prompt=(
            "A serene garden path winds through manicured greenery, leading toward a dark building "
            "adorned with framed insect displays, under a soft overcast sky. A wet brick pathway "
            "leads straight into the distance, flanked by detailed hedges, stone borders, and lush trees. "
            "Crisp natural textures, realistic lighting, steady first-person walkthrough."
        ),
        trajectory_gpu="w*35",
        num_frames_gpu=36,
        revisit_latent_idx_gpu=None,
        trajectory_dry="w*11",
        num_frames_dry=12,
        revisit_latent_idx_dry=None,
    ),
    "spatial_revisit": StressScenario(
        name="spatial_revisit",
        title="空间重访与闭环一致性测试 (离开 >20f 后精准返航)",
        description="先前进 17 步离开起点，随后精确后退 17 步在 latent 第 34 帧（已触发 >20f 窗口驱逐）返回起始位姿 I，定量对比初始帧与重访帧 PSNR/SSIM。",
        prompt=(
            "A quiet, rainy urban street in South Korea features reflective red tiles, distinct shopfronts "
            "with crisp Korean signs, stone bollards, and a solitary figure under an umbrella at a crosswalk. "
            "Rich architectural landmarks and sharp wet pavement reflections under soft diffused daylight."
        ),
        trajectory_gpu="w*17,s*17,w*1",
        num_frames_gpu=36,
        revisit_latent_idx_gpu=34,
        trajectory_dry="w*5,s*5,w*1",
        num_frames_dry=12,
        revisit_latent_idx_dry=10,
    ),
    "high_freq_action": StressScenario(
        name="high_freq_action",
        title="高频大幅度动作与急停急进测试",
        description="每 2 latent 帧（约 0.5s）高频切换左右大幅转向、急进急退与左右平移，检测 PRoPE 动作跟随延迟、几何撕裂与残影。",
        prompt=(
            "A rainy modern urban street features tall glass-and-concrete buildings, crisp vertical window "
            "grids, wet asphalt, crosswalk stripes, and yellow-green roadside foliage under a gray overcast sky. "
            "High-contrast architectural lines, realistic handheld camera perspective."
        ),
        trajectory_gpu="l*2,j*2,w*2,s*2,d*2,a*2,l*2,j*2,w*2,s*2,d*2,a*2,l*2,j*2,w*2,s*2,d*2,a*1",
        num_frames_gpu=36,
        revisit_latent_idx_gpu=None,
        trajectory_dry="l*2,j*2,w*2,s*2,d*2,a*1",
        num_frames_dry=12,
        revisit_latent_idx_dry=None,
    ),
    "occlusion_recovery": StressScenario(
        name="occlusion_recovery",
        title="视角移开/遮挡后再扫回原目标测试",
        description="先大幅左转 36° 并俯视 12° 使初始主目标移出视野，再严格反向抬起 12° 并右转 36° 于 latent 第 32 帧（已触发 >20f 驱逐）扫回初始位姿 I。",
        prompt=(
            "A serene mountain village road is framed by detailed traditional wooden houses, parked vintage "
            "cars along the roadside, snow-dusted stone walls, and distant misty pine peaks under a clear blue sky. "
            "Sharp foreground landmarks and clear depth cues."
        ),
        trajectory_gpu="j*12,k*4,i*4,l*12,w*3",
        num_frames_gpu=36,
        revisit_latent_idx_gpu=32,
        trajectory_dry="j*4,k*1,i*1,l*4,w*1",
        num_frames_dry=12,
        revisit_latent_idx_dry=10,
    ),
}


def _expand_trajectory_actions(traj_str: str) -> list[str]:
    """将轨迹字符串展开为逐 latent 帧的动作标签列表（第 0 帧恒为 INIT）。"""
    actions = ["INIT"]
    for raw_seg in traj_str.strip().split(","):
        seg = raw_seg.strip()
        if not seg:
            continue
        key, count_s = seg.split("*")
        actions.extend([key.strip()] * int(count_s.strip()))
    return actions


def _pixel_idx_to_latent_idx(pixel_idx: int) -> int:
    """Wan2.1 3D Causal VAE 映射：latent 0 -> pixel 0；latent i (i>=1) -> pixels [4i-3, 4i]。"""
    if pixel_idx <= 0:
        return 0
    return ((pixel_idx - 1) // 4) + 1


def _latent_idx_to_pixel_range(latent_idx: int, total_pixel_frames: int) -> tuple[int, int]:
    """返回 latent_idx 对应的像素帧闭区间 [p_start, p_end]。"""
    if latent_idx <= 0:
        return 0, 0
    p_start = min(total_pixel_frames - 1, 1 + (latent_idx - 1) * 4)
    p_end = min(total_pixel_frames - 1, 4 * latent_idx)
    return p_start, p_end


# ---------------------------------------------------------------------------
# 模型加载与 L4 防 OOM 分块流式 3D VAE 解码
# ---------------------------------------------------------------------------


class _ToyVAEWrapper:
    """与 Wan21VAE 保持相同 .model / .scale / .device / .dtype 接口的 CPU 缩微封装。"""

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


def _build_dry_run_components(device: torch.device, dtype: torch.dtype):
    """基于 ./minWM/ 真实 CausalWan21Model + Wan21VAE_ + Wan21Adapter + CMSolver 构造缩微 CPU 组件。"""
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
        local_attn_size=8,
        sink_size=0,
        qk_norm=True,
        cross_attn_norm=True,
        use_prope=True,
        num_frame_per_block=4,
    ).to(device=device, dtype=dtype)
    model.eval()

    # 为缩微测试的 prope_o 赋予极小非零初始化，确保相机分支真实参与计算
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".self_attn.prope_o.weight" in name:
                p.normal_(mean=0.0, std=0.02)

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


def _load_real_components(base_dir: Path, stage_ckpt: Path, device: torch.device, dtype: torch.dtype):
    """加载真实 Wan2.1-1.3B 组件，强制 T5 与 VAE 初始驻留 CPU 以保护 L4 显存。"""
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
    model = model.to(device="cpu", dtype=dtype).eval()

    prope_audit = _verify_prope_o_loaded(model)
    if not prope_audit["all_covered_nonzero"]:
        raise RuntimeError(f"[ERROR] prope_o 权重未全部覆盖为非零有限值: {prope_audit}")

    text_encoder = Wan21TextEncoder(
        checkpoint_path=str(base_dir / "models_t5_umt5-xxl-enc-bf16.pth"),
        tokenizer_path=str(base_dir / "google/umt5-xxl/"),
        text_len=512,
    ).to("cpu").eval()

    # VAE 先在 CPU 初始化，DiT 推理完再上卡解码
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
    """一次性编码所有场景文本并立即将 umt5-xxl 卸载回 CPU，避免与 DiT/KV Cache 争抢显存。"""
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
    """使用 Wan21VAE_.cached_decode 执行严格数学等价的分块流式 3D VAE 解码。

    调用前确保 DiT 与 KV Cache 已从 GPU 卸载/释放。
    每解码 chunk_frames 个 latent 帧后立即把像素块搬回 CPU，使显存峰值与总帧数无关。
    """
    t0 = time.perf_counter()
    # latents_bfchw: [1, F, C, H, W] -> z_full: [1, C, F, H, W]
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
                # [1, 3, T_chunk_pix, H, W] -> clamp [-1, 1] -> [0, 1] -> CPU float32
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

    video_bcthw = torch.cat(cpu_chunks, dim=2)  # [1, 3, T_pix, H, W]
    if not bool(torch.isfinite(video_bcthw).all().item()):
        raise RuntimeError("[ERROR] 3D VAE 分块解码输出包含 NaN/Inf！")

    # -> [T_pix, H, W, 3] uint8 RGB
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
# 客观指标计算（纯 NumPy，零脆弱外链依赖）
# ---------------------------------------------------------------------------


def _rgb_to_luma(frames_u8: np.ndarray) -> np.ndarray:
    f = frames_u8.astype(np.float32)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def _laplacian_variance(luma_hw: np.ndarray) -> float:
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


def _compute_psnr(img_a_u8: np.ndarray, img_b_u8: np.ndarray) -> float:
    diff = img_a_u8.astype(np.float32) - img_b_u8.astype(np.float32)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-10:
        return 100.0
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


def _box_filter_2d(x: np.ndarray, k: int = 7) -> np.ndarray:
    """纯 NumPy 2D 均值滤波（基于积分图），用于局部窗口 SSIM 计算。"""
    pad = k // 2
    xp = np.pad(x, ((pad, pad), (pad, pad)), mode="reflect")
    # 积分图（行列前补 0）
    csum = np.pad(xp, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    h, w = x.shape
    s = csum[k : k + h, k : k + w] - csum[0:h, k : k + w] - csum[k : k + h, 0:w] + csum[0:h, 0:w]
    return s / float(k * k)


def _compute_ssim(img_a_u8: np.ndarray, img_b_u8: np.ndarray) -> float:
    ya = _rgb_to_luma(img_a_u8[None])[0]
    yb = _rgb_to_luma(img_b_u8[None])[0]
    k = 7 if min(ya.shape) >= 7 else 3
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
    ssim_map = num / (den + 1e-12)
    return float(np.mean(ssim_map))


def _compute_scenario_metrics(
    frames_u8: np.ndarray,
    *,
    local_attn_size: int,
    num_frame_per_block: int,
    revisit_latent_idx: int | None,
    pose_closure_err: float | None,
) -> dict[str, Any]:
    t_pix = int(frames_u8.shape[0])
    lumas = _rgb_to_luma(frames_u8)  # [T, H, W]
    frames_f = frames_u8.astype(np.float32)

    lap_vars: list[float] = []
    luma_means: list[float] = []
    sat_means: list[float] = []
    motion_maes: list[float] = [0.0]

    for i in range(t_pix):
        lap_vars.append(round(_laplacian_variance(lumas[i]), 4))
        luma_means.append(round(float(np.mean(lumas[i])), 3))
        cmax = np.max(frames_f[i], axis=-1)
        cmin = np.min(frames_f[i], axis=-1)
        sat = (cmax - cmin) / (cmax + 1e-6)
        sat_means.append(round(float(np.mean(sat)), 4))
        if i > 0:
            motion_maes.append(round(float(np.mean(np.abs(frames_f[i] - frames_f[i - 1]))), 4))

    # 全黑/全白异常帧检测
    frame_means = frames_f.mean(axis=(1, 2, 3))
    frame_maxs = frames_f.max(axis=(1, 2, 3))
    black_frames = [int(i) for i in range(t_pix) if frame_means[i] < 1.0 and frame_maxs[i] < 5.0]
    white_frames = [int(i) for i in range(t_pix) if frame_means[i] > 254.0]

    # 窗口驱逐首像素帧（latent 块进入 f_end > local_attn_size 的第一帧）
    evict_pixel_start = None
    for p in range(t_pix):
        lat_i = _pixel_idx_to_latent_idx(p)
        blk_i = lat_i // num_frame_per_block
        if local_attn_size != -1 and (blk_i + 1) * num_frame_per_block > local_attn_size:
            evict_pixel_start = p
            break

    # 清晰度保持率：前 20% 帧 vs 后 20% 帧
    seg_len = max(1, t_pix // 5)
    early_lap = float(np.mean(lap_vars[:seg_len]))
    late_lap = float(np.mean(lap_vars[-seg_len:]))
    sharpness_retention_ratio = round(late_lap / max(early_lap, 1e-6), 4)

    # 自动定位清晰度显著下降区间（低于前段均值 60% 的连续帧）
    blur_drop_frames = [int(i) for i, v in enumerate(lap_vars) if early_lap > 1e-3 and v < 0.6 * early_lap]
    # 自动定位疑似僵死区间（运动 MAE < 0.3，跳过第 0 帧）
    freeze_frames = [int(i) for i in range(1, t_pix) if motion_maes[i] < 0.3]

    # 重访一致性（若场景有 revisit_latent_idx）
    revisit_metrics: dict[str, Any] | None = None
    if revisit_latent_idx is not None:
        p_start, p_end = _latent_idx_to_pixel_range(revisit_latent_idx, t_pix)
        candidates = list(range(p_start, p_end + 1))
        psnrs = [_compute_psnr(frames_u8[0], frames_u8[p]) for p in candidates]
        ssims = [_compute_ssim(frames_u8[0], frames_u8[p]) for p in candidates]
        best_pos = int(np.argmax(psnrs))
        revisit_metrics = {
            "ref_pixel_idx": 0,
            "revisit_latent_idx": int(revisit_latent_idx),
            "revisit_pixel_range": [int(p_start), int(p_end)],
            "best_revisit_pixel_idx": int(candidates[best_pos]),
            "psnr_best_db": round(float(psnrs[best_pos]), 3),
            "ssim_best": round(float(ssims[best_pos]), 4),
            "psnr_end_db": round(float(psnrs[-1]), 3),
            "ssim_end": round(float(ssims[-1]), 4),
            "pose_closure_l_inf_err": round(float(pose_closure_err), 6) if pose_closure_err is not None else None,
        }

    first_last_psnr = round(_compute_psnr(frames_u8[0], frames_u8[-1]), 3)
    first_last_ssim = round(_compute_ssim(frames_u8[0], frames_u8[-1]), 4)

    return {
        "num_pixel_frames": t_pix,
        "resolution": [int(frames_u8.shape[1]), int(frames_u8.shape[2])],
        "eviction_pixel_start": evict_pixel_start,
        "laplacian_var_early_mean": round(early_lap, 4),
        "laplacian_var_late_mean": round(late_lap, 4),
        "sharpness_retention_ratio": sharpness_retention_ratio,
        "motion_mae_mean": round(float(np.mean(motion_maes[1:])) if t_pix > 1 else 0.0, 4),
        "motion_mae_max": round(float(np.max(motion_maes[1:])) if t_pix > 1 else 0.0, 4),
        "luma_mean_start": luma_means[0],
        "luma_mean_end": luma_means[-1],
        "saturation_mean_start": sat_means[0],
        "saturation_mean_end": sat_means[-1],
        "first_vs_last_psnr_db": first_last_psnr,
        "first_vs_last_ssim": first_last_ssim,
        "revisit_metrics": revisit_metrics,
        "black_frame_indices": black_frames,
        "white_frame_indices": white_frames,
        "blur_drop_frame_count": len(blur_drop_frames),
        "blur_drop_first_frame": blur_drop_frames[0] if blur_drop_frames else None,
        "freeze_frame_count": len(freeze_frames),
        "series": {
            "laplacian_var": lap_vars,
            "motion_mae": motion_maes,
            "luma_mean": luma_means,
            "saturation_mean": sat_means,
        },
    }


# ---------------------------------------------------------------------------
# 视频 HUD 叠加与诊断拼图 PNG 生成
# ---------------------------------------------------------------------------


def _annotate_frames_hud(
    frames_u8: np.ndarray,
    *,
    scenario_name: str,
    actions_per_latent: list[str],
    num_latent_frames: int,
    local_attn_size: int,
    num_frame_per_block: int,
    metrics: dict[str, Any],
    seed: int,
) -> np.ndarray:
    """在每帧顶部/底部叠加帧号、latent 块号、是否触发 >20f 驱逐标记、当前动作与客观指标。"""
    t_pix, h_px, w_px, _ = frames_u8.shape
    out = np.empty_like(frames_u8)
    lap_series = metrics["series"]["laplacian_var"]
    mot_series = metrics["series"]["motion_mae"]

    top_h = min(max(18, h_px // 16), 34)
    bot_h = min(max(14, h_px // 22), 24)

    for p in range(t_pix):
        lat_i = min(num_latent_frames - 1, _pixel_idx_to_latent_idx(p))
        blk_i = lat_i // num_frame_per_block
        evicted = bool(local_attn_size != -1 and (blk_i + 1) * num_frame_per_block > local_attn_size)
        raw_act = actions_per_latent[lat_i] if lat_i < len(actions_per_latent) else "?"
        act_str = ACTION_LABELS.get(raw_act, raw_act)

        img = Image.fromarray(frames_u8[p], mode="RGB").convert("RGBA")
        overlay = Image.new("RGBA", (w_px, h_px), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # 顶部半透明深底条
        draw.rectangle([0, 0, w_px, top_h], fill=(10, 14, 22, 185))
        # 右侧驱逐状态徽章
        badge_text = f"EVICT>{local_attn_size}f" if evicted else f"WIN<={local_attn_size}f"
        badge_bg = (205, 42, 42, 230) if evicted else (34, 139, 64, 210)
        badge_w = min(w_px // 3, max(78, len(badge_text) * 7 + 12))
        draw.rectangle([w_px - badge_w - 4, 2, w_px - 4, top_h - 2], fill=badge_bg)

        top_text = (
            f"{scenario_name} | F:{p:03d}/{t_pix:03d} | LAT:{lat_i:02d}/{num_latent_frames:02d} "
            f"| BLK:{blk_i:02d} | ACT:{act_str}"
        )
        draw.text((6, max(2, (top_h - 10) // 2)), top_text, fill=(245, 248, 255, 255))
        draw.text((w_px - badge_w + 2, max(2, (top_h - 10) // 2)), badge_text, fill=(255, 255, 255, 255))

        # 底部指标条（仅当分辨率足够高时显示）
        if h_px >= 64:
            draw.rectangle([0, h_px - bot_h, w_px, h_px], fill=(10, 14, 22, 160))
            bot_text = f"LapVar:{lap_series[p]:.1f} | MotMAE:{mot_series[p]:.2f} | Seed:{seed}"
            draw.text((6, h_px - bot_h + max(2, (bot_h - 10) // 2)), bot_text, fill=(210, 225, 240, 255))

        comp = Image.alpha_composite(img, overlay).convert("RGB")
        out[p] = np.asarray(comp, dtype=np.uint8)

    return out


def _render_diagnostic_png_matplotlib(
    out_png: Path,
    *,
    scenario: StressScenario,
    frames_u8: np.ndarray,
    metrics: dict[str, Any],
    local_attn_size: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_pix = frames_u8.shape[0]
    evict_p = metrics.get("eviction_pixel_start")
    rev = metrics.get("revisit_metrics")
    xs = np.arange(t_pix)

    fig = plt.figure(figsize=(14, 9.5), dpi=130)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.15, 0.9, 0.9], hspace=0.38, wspace=0.18)

    # Row 0: 关键帧或重访对比
    if rev is not None:
        best_p = int(rev["best_revisit_pixel_idx"])
        mid_p = t_pix // 2
        diff_vis = np.abs(frames_u8[0].astype(np.float32) - frames_u8[best_p].astype(np.float32)).mean(axis=-1)
        panels = [
            (frames_u8[0], f"Init Ref (F=0, LAT=0)", None),
            (frames_u8[mid_p], f"Mid Rollout (F={mid_p})", None),
            (frames_u8[best_p], f"Revisit (F={best_p}, LAT={rev['revisit_latent_idx']})", None),
            (diff_vis, f"|Init - Revisit| PSNR={rev['psnr_best_db']:.2f}dB SSIM={rev['ssim_best']:.3f}", "inferno"),
        ]
    else:
        idxs = sorted({0, t_pix // 3, (2 * t_pix) // 3, t_pix - 1})
        while len(idxs) < 4:
            idxs.append(t_pix - 1)
        panels = [(frames_u8[idx], f"F={idx} (LAT={_pixel_idx_to_latent_idx(idx)})", None) for idx in idxs[:4]]

    for col, (img_data, title, cmap) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        if cmap is None:
            ax.imshow(img_data)
        else:
            ax.imshow(img_data, cmap=cmap, vmin=0, vmax=128)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    # Row 1: Laplacian 锐度 + 帧间运动响应
    ax_lap = fig.add_subplot(gs[1, :2])
    ax_lap.plot(xs, metrics["series"]["laplacian_var"], color="#1f77b4", linewidth=1.6, label="Laplacian Var")
    if evict_p is not None:
        ax_lap.axvline(evict_p, color="#d62728", linestyle="--", linewidth=1.3, label=f"Evict >{local_attn_size}f (F={evict_p})")
    ax_lap.set_title(f"High-Freq Sharpness (Retention={metrics['sharpness_retention_ratio']:.2f}x)", fontsize=10)
    ax_lap.set_xlabel("Pixel Frame")
    ax_lap.set_ylabel("Laplacian Var")
    ax_lap.grid(alpha=0.25)
    ax_lap.legend(fontsize=8)

    ax_mot = fig.add_subplot(gs[1, 2:])
    ax_mot.plot(xs, metrics["series"]["motion_mae"], color="#ff7f0e", linewidth=1.6, label="Frame Diff MAE")
    if evict_p is not None:
        ax_mot.axvline(evict_p, color="#d62728", linestyle="--", linewidth=1.3, label=f"Evict >{local_attn_size}f")
    ax_mot.set_title(f"Frame-to-Frame Motion Response (Mean={metrics['motion_mae_mean']:.2f})", fontsize=10)
    ax_mot.set_xlabel("Pixel Frame")
    ax_mot.set_ylabel("MAE [0-255]")
    ax_mot.grid(alpha=0.25)
    ax_mot.legend(fontsize=8)

    # Row 2: 亮度与饱和度漂移
    ax_luma = fig.add_subplot(gs[2, :2])
    ax_luma.plot(xs, metrics["series"]["luma_mean"], color="#2ca02c", linewidth=1.6, label="Luma Mean")
    if evict_p is not None:
        ax_luma.axvline(evict_p, color="#d62728", linestyle="--", linewidth=1.3)
    ax_luma.set_title("Luminance Drift", fontsize=10)
    ax_luma.set_xlabel("Pixel Frame")
    ax_luma.set_ylabel("Luma [0-255]")
    ax_luma.grid(alpha=0.25)

    ax_sat = fig.add_subplot(gs[2, 2:])
    ax_sat.plot(xs, metrics["series"]["saturation_mean"], color="#9467bd", linewidth=1.6, label="Saturation Mean")
    if evict_p is not None:
        ax_sat.axvline(evict_p, color="#d62728", linestyle="--", linewidth=1.3)
    ax_sat.set_title("Color Saturation Drift", fontsize=10)
    ax_sat.set_xlabel("Pixel Frame")
    ax_sat.set_ylabel("Saturation [0-1]")
    ax_sat.grid(alpha=0.25)

    fig.suptitle(f"Phase 4 Stress Diagnostic: {scenario.name} — {scenario.title}", fontsize=12, fontweight="bold")
    fig.savefig(str(out_png), bbox_inches="tight")
    plt.close(fig)


def _render_diagnostic_png_pil_fallback(
    out_png: Path,
    *,
    scenario: StressScenario,
    frames_u8: np.ndarray,
    metrics: dict[str, Any],
    local_attn_size: int,
) -> None:
    """无 matplotlib 时的纯 Pillow 诊断拼图渲染器（用于本地 minwm-cpu 冒烟自检）。"""
    t_pix = frames_u8.shape[0]
    evict_p = metrics.get("eviction_pixel_start")
    rev = metrics.get("revisit_metrics")

    canvas_w, canvas_h = 1280, 760
    canvas = Image.new("RGB", (canvas_w, canvas_h), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)

    # 顶部标题
    draw.rectangle([0, 0, canvas_w, 42], fill=(24, 34, 52))
    header = (
        f"Phase 4 Stress Diagnostic (PIL Renderer): {scenario.name} | "
        f"Frames={t_pix} | SharpnessRet={metrics['sharpness_retention_ratio']:.2f}x | "
        f"MotMAE={metrics['motion_mae_mean']:.2f}"
    )
    draw.text((16, 14), header, fill=(255, 255, 255))

    # Row 0: 4 张缩略图 / 重访对比
    if rev is not None:
        best_p = int(rev["best_revisit_pixel_idx"])
        mid_p = t_pix // 2
        diff_gray = np.clip(
            np.abs(frames_u8[0].astype(np.float32) - frames_u8[best_p].astype(np.float32)).mean(axis=-1) * 2.0,
            0,
            255,
        ).astype(np.uint8)
        diff_rgb = np.stack([diff_gray, diff_gray // 2, 255 - diff_gray], axis=-1)
        panels = [
            (frames_u8[0], "Init Ref (F=0)"),
            (frames_u8[mid_p], f"Mid (F={mid_p})"),
            (frames_u8[best_p], f"Revisit (F={best_p})"),
            (diff_rgb, f"Diff PSNR={rev['psnr_best_db']:.1f}dB SSIM={rev['ssim_best']:.3f}"),
        ]
    else:
        idxs = sorted({0, t_pix // 3, (2 * t_pix) // 3, t_pix - 1})
        while len(idxs) < 4:
            idxs.append(t_pix - 1)
        panels = [(frames_u8[idx], f"F={idx} (LAT={_pixel_idx_to_latent_idx(idx)})") for idx in idxs[:4]]

    thumb_w, thumb_h = 296, 180
    for idx, (arr, label) in enumerate(panels):
        x0 = 20 + idx * (thumb_w + 18)
        y0 = 58
        im = Image.fromarray(arr, mode="RGB").resize((thumb_w, thumb_h), Image.Resampling.BILINEAR)
        canvas.paste(im, (x0, y0))
        draw.rectangle([x0, y0, x0 + thumb_w, y0 + thumb_h], outline=(160, 170, 185), width=1)
        draw.text((x0 + 4, y0 + thumb_h + 4), label, fill=(30, 40, 55))

    # 绘制 2x2 折线图
    def _draw_curve(box: tuple[int, int, int, int], values: list[float], title: str, color: tuple[int, int, int]) -> None:
        x0, y0, x1, y1 = box
        draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=(180, 190, 205), width=1)
        draw.text((x0 + 10, y0 + 6), title, fill=(25, 35, 50))
        px0, py0, px1, py1 = x0 + 45, y0 + 28, x1 - 16, y1 - 24
        draw.rectangle([px0, py0, px1, py1], outline=(220, 226, 234), width=1)
        if not values:
            return
        vmin, vmax = min(values), max(values)
        span = max(vmax - vmin, 1e-6)
        n = len(values)
        pts = []
        for i, v in enumerate(values):
            tx = px0 + (px1 - px0) * (i / max(1, n - 1))
            ty = py1 - (py1 - py0) * ((v - vmin) / span)
            pts.append((tx, ty))
        if len(pts) >= 2:
            draw.line(pts, fill=color, width=2)
        if evict_p is not None and n > 1:
            ex = px0 + (px1 - px0) * (evict_p / (n - 1))
            draw.line([(ex, py0), (ex, py1)], fill=(215, 45, 45), width=2)
            draw.text((min(ex + 4, px1 - 80), py0 + 2), f"Evict>{local_attn_size}f", fill=(215, 45, 45))
        draw.text((x0 + 4, py0), f"{vmax:.1f}", fill=(90, 100, 115))
        draw.text((x0 + 4, py1 - 10), f"{vmin:.1f}", fill=(90, 100, 115))

    _draw_curve((20, 275, 625, 500), metrics["series"]["laplacian_var"], "High-Freq Sharpness (Laplacian Var)", (31, 119, 180))
    _draw_curve((655, 275, 1260, 500), metrics["series"]["motion_mae"], "Frame-to-Frame Motion Response (MAE)", (255, 127, 14))
    _draw_curve((20, 520, 625, 740), metrics["series"]["luma_mean"], "Luminance Drift (Luma Mean)", (44, 160, 44))
    _draw_curve((655, 520, 1260, 740), metrics["series"]["saturation_mean"], "Color Saturation Drift", (148, 103, 189))

    canvas.save(str(out_png))


def _save_diagnostic_png(
    out_png: Path,
    *,
    scenario: StressScenario,
    frames_u8: np.ndarray,
    metrics: dict[str, Any],
    local_attn_size: int,
) -> str:
    try:
        _render_diagnostic_png_matplotlib(
            out_png,
            scenario=scenario,
            frames_u8=frames_u8,
            metrics=metrics,
            local_attn_size=local_attn_size,
        )
        return "matplotlib"
    except ImportError:
        _render_diagnostic_png_pil_fallback(
            out_png,
            scenario=scenario,
            frames_u8=frames_u8,
            metrics=metrics,
            local_attn_size=local_attn_size,
        )
        return "pil_fallback"


# ---------------------------------------------------------------------------
# 单场景自回归推理 + 显存保护执行流
# ---------------------------------------------------------------------------


def _run_single_scenario(
    *,
    scenario: StressScenario,
    model: nn.Module,
    vae: Any,
    adapter: Any,
    sampler: Any,
    cond_cpu: dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
    latent_h: int,
    latent_w: int,
    vae_chunk_frames: int,
    fps: int,
    seed: int,
    output_dir: Path,
    dry_run_cpu: bool,
) -> dict[str, Any]:
    from minwm.processors.camera import make_camera_tensors
    from video_io import write_video_rgb_uint8

    num_frames = scenario.num_frames_dry if dry_run_cpu else scenario.num_frames_gpu
    traj_str = scenario.trajectory_dry if dry_run_cpu else scenario.trajectory_gpu
    revisit_lat_idx = scenario.revisit_latent_idx_dry if dry_run_cpu else scenario.revisit_latent_idx_gpu

    num_frame_per_block = int(getattr(model, "num_frame_per_block", 4))
    local_attn_size = int(getattr(model, "local_attn_size", -1))
    if num_frames % num_frame_per_block != 0:
        raise ValueError(f"num_frames={num_frames} 必须能被 num_frame_per_block={num_frame_per_block} 整除")

    actions_per_latent = _expand_trajectory_actions(traj_str)
    if len(actions_per_latent) != num_frames:
        raise ValueError(
            f"场景 {scenario.name} 轨迹长度 {len(actions_per_latent)} 与 num_frames={num_frames} 不匹配: {traj_str}"
        )

    viewmats, ks = make_camera_tensors(traj_str, device=device, dtype=dtype)
    pose_closure_err = None
    if revisit_lat_idx is not None:
        vm0 = viewmats[0, 0].detach().float().cpu().numpy()
        vm_rev = viewmats[0, revisit_lat_idx].detach().float().cpu().numpy()
        pose_closure_err = float(np.max(np.abs(vm0 - vm_rev)))

    _set_seed(seed)
    patch_h, patch_w = model.patch_size[1], model.patch_size[2]
    frame_seqlen = (latent_h // patch_h) * (latent_w // patch_w)
    seq_len = num_frames * frame_seqlen
    num_blocks = num_frames // num_frame_per_block

    # 1) DiT 上卡，确保 VAE 在 CPU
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
        raise RuntimeError(f"[ERROR] 场景 {scenario.name} 生成的 latent 包含 NaN/Inf！")

    latents_cpu = output_latents.detach().cpu()

    # 2) 释放双套 KV Cache 并将 DiT 卸载回 CPU，为 3D VAE 解码腾出全部显存
    del cache, output_latents, noise, cond, viewmats, ks
    if device.type == "cuda":
        model.to("cpu")
        _cleanup_cuda()

    # 3) 分块流式 3D VAE 解码（严格数学等价于整段 decode，但显存恒定）
    frames_u8, vae_peak_gib, vae_elapsed_sec = _chunked_vae_decode_to_rgb_u8(
        vae,
        latents_cpu,
        device=device,
        chunk_frames=vae_chunk_frames,
    )

    # 4) 客观指标计算
    metrics = _compute_scenario_metrics(
        frames_u8,
        local_attn_size=local_attn_size,
        num_frame_per_block=num_frame_per_block,
        revisit_latent_idx=revisit_lat_idx,
        pose_closure_err=pose_closure_err,
    )

    # 5) 画面 HUD 叠加 + video_io 写出 mp4
    annotated = _annotate_frames_hud(
        frames_u8,
        scenario_name=scenario.name,
        actions_per_latent=actions_per_latent,
        num_latent_frames=num_frames,
        local_attn_size=local_attn_size,
        num_frame_per_block=num_frame_per_block,
        metrics=metrics,
        seed=seed,
    )
    mp4_path = output_dir / f"{scenario.name}_annotated.mp4"
    video_backend = write_video_rgb_uint8(annotated, mp4_path, fps=fps)

    # 6) 诊断拼图 PNG
    png_path = output_dir / f"{scenario.name}_diagnostic.png"
    plot_backend = _save_diagnostic_png(
        png_path,
        scenario=scenario,
        frames_u8=frames_u8,
        metrics=metrics,
        local_attn_size=local_attn_size,
    )

    print(
        f"[INFO] 场景 {scenario.name} 完成 | lat={num_frames}f pix={frames_u8.shape[0]}f "
        f"| DiT={dit_elapsed_sec}s (peak {dit_peak_gib} GiB) | VAE={vae_elapsed_sec}s (peak {vae_peak_gib} GiB) "
        f"| SharpRet={metrics['sharpness_retention_ratio']:.2f}x | video={video_backend} | plot={plot_backend}",
        flush=True,
    )

    return {
        "scenario": scenario.name,
        "title": scenario.title,
        "description": scenario.description,
        "prompt": scenario.prompt,
        "trajectory": traj_str,
        "num_latent_frames": num_frames,
        "local_attn_size": local_attn_size,
        "num_frame_per_block": num_frame_per_block,
        "seed": seed,
        "dit_elapsed_sec": dit_elapsed_sec,
        "dit_peak_mem_gib": dit_peak_gib,
        "vae_elapsed_sec": vae_elapsed_sec,
        "vae_peak_mem_gib": vae_peak_gib,
        "vae_chunk_frames": vae_chunk_frames,
        "video_encode_backend": video_backend,
        "plot_backend": plot_backend,
        "annotated_mp4": mp4_path.name,
        "diagnostic_png": png_path.name,
        "block_timings": block_timings,
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# Markdown 汇总报告、Drive 同步与释放实例
# ---------------------------------------------------------------------------


def _render_markdown_summary(report: dict[str, Any]) -> str:
    env = report["environment"]
    lines = [
        "# Phase 4 压力测试与翻车边界客观指标汇总",
        "",
        f"- **采样时间 (UTC)**：`{env['timestamp_utc']}`",
        f"- **运行模式**：`{'dry_run_cpu' if report['dry_run_cpu'] else 'gpu_real_1.3b'}`",
        f"- **硬件**：`{env['gpu_name']}`（显存 `{env['gpu_memory_gib']} GiB`）",
        f"- **注意力后端**：`{env['active_attention_backend']}`",
        f"- **随机种子**：`{report['seed']}` | **3D VAE 分块大小**：`{report['vae_chunk_frames']}` latent 帧/块",
        f"- **T5 文本编码峰值显存**：`{report['t5_peak_mem_gib']} GiB`（编码完立即卸载回 CPU）",
        "",
        "## 压测场景客观指标总表",
        "",
        "| 场景 | Latent/像素帧 | 驱逐起始帧 | DiT 耗时 / 峰值显存 | VAE 耗时 / 峰值显存 | 清晰度保持率 | 运动 MAE (均值/峰值) | 重访 PSNR / SSIM | 自动异常提示 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for item in report["scenarios"]:
        m = item["metrics"]
        rev = m.get("revisit_metrics")
        rev_str = f"`{rev['psnr_best_db']:.2f} dB` / `{rev['ssim_best']:.3f}`" if rev else "—"
        anomalies = []
        if m["black_frame_indices"]:
            anomalies.append(f"黑帧×{len(m['black_frame_indices'])}")
        if m["white_frame_indices"]:
            anomalies.append(f"过曝×{len(m['white_frame_indices'])}")
        if m["blur_drop_frame_count"] > 0:
            anomalies.append(f"锐度跌破60%(首帧F={m['blur_drop_first_frame']},共{m['blur_drop_frame_count']}帧)")
        if m["freeze_frame_count"] > 0:
            anomalies.append(f"疑似僵死×{m['freeze_frame_count']}帧")
        anom_str = "；".join(anomalies) if anomalies else "无硬阈值告警"

        lines.append(
            f"| `{item['scenario']}` | `{item['num_latent_frames']}f / {m['num_pixel_frames']}f` | "
            f"`F={m['eviction_pixel_start']}` | `{item['dit_elapsed_sec']}s / {item['dit_peak_mem_gib']} GiB` | "
            f"`{item['vae_elapsed_sec']}s / {item['vae_peak_mem_gib']} GiB` | "
            f"**`{m['sharpness_retention_ratio']:.2f}x`** | "
            f"`{m['motion_mae_mean']:.2f} / {m['motion_mae_max']:.2f}` | "
            f"{rev_str} | {anom_str} |"
        )

    lines.extend(
        [
            "",
            "## 产物清单",
            "",
            "- 每个场景均已生成带 HUD 字幕叠加的 `<scenario>_annotated.mp4` 与客观指标诊断拼图 `<scenario>_diagnostic.png`。",
            "- 完整逐帧曲线数据位于同目录 `stress_metrics.json`，请结合人工观片填写 `repro_work/docs/failure_analysis.md`。",
            "",
        ]
    )
    return "\n".join(lines)


def _sync_outputs(local_out: Path, drive_out: Path | None) -> None:
    if drive_out is None:
        return
    dst = drive_out if drive_out.name == "phase4_stress" else (drive_out / "phase4_stress")
    dst.mkdir(parents=True, exist_ok=True)
    for item in local_out.iterdir():
        if item.is_file() and item.suffix in {".mp4", ".png", ".json", ".md", ".log", ".txt"}:
            shutil.copy2(item, dst / item.name)
    print(f"[INFO] 已同步 Phase 4 压测产物至 Google Drive: {dst}", flush=True)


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
    p = argparse.ArgumentParser(description="Wan2.1-1.3B Phase 4 压力测试与翻车边界分析脚本")
    p.add_argument("--minwm-dir", type=Path, default=Path("./minWM"))
    p.add_argument("--ckpt-dir", type=Path, default=Path("/content/checkpoints"))
    p.add_argument("--output-dir", type=Path, default=Path("/content/repro_outputs/phase4_stress"))
    p.add_argument("--drive-out", type=Path, default=None, help="Google Drive 产物同步目录（视频/拼图/报告）")
    p.add_argument(
        "--scenarios",
        type=str,
        default="long_drift,spatial_revisit,high_freq_action,occlusion_recovery",
        help="逗号分隔的场景名列表，可选: long_drift, spatial_revisit, high_freq_action, occlusion_recovery",
    )
    p.add_argument("--seed", type=int, default=0, help="固定随机种子")
    p.add_argument("--fps", type=int, default=16, help="输出视频帧率（对齐官方配置 16fps）")
    p.add_argument(
        "--vae-chunk-frames",
        type=int,
        default=4,
        help="3D VAE 分块流式解码每次处理的 latent 帧数（默认 4，保护 L4 显存）",
    )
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
    selected_names = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    unknown = [s for s in selected_names if s not in SCENARIOS]
    if unknown:
        raise ValueError(f"未知压测场景: {unknown}，可选: {list(SCENARIOS.keys())}")
    if not selected_names:
        raise ValueError("至少需要通过 --scenarios 指定一个压测场景！")

    exit_code = 0
    try:
        if not args.dry_run_cpu:
            _assert_not_drive_path(args.ckpt_dir, "--ckpt-dir")
        _ensure_minwm_on_path(args.minwm_dir)
        _ensure_colab_dir_on_path()

        if args.dry_run_cpu:
            # 仅在纯 CPU 缩微冒烟分支禁用 dynamo，避免无 C++/Triton 环境报错
            if hasattr(torch, "_dynamo"):
                torch._dynamo.config.disable = True
            device = torch.device("cpu")
            dtype = torch.float32
            latent_h, latent_w = 8, 12  # 解码后 64x96 像素，极速冒烟
            if args.output_dir == Path("/content/repro_outputs/phase4_stress"):
                args.output_dir = Path("/tmp/phase4_stress_dry_run")
        else:
            if not torch.cuda.is_available():
                raise RuntimeError("[ERROR] 未检测到 CUDA GPU，拒绝静默回退至 CPU！（本地冒烟请显式传 --dry-run-cpu）")
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("[ERROR] 当前 GPU 不支持 bfloat16，拒绝静默降级至 fp32！")
            device = torch.device("cuda:0")
            dtype = torch.bfloat16
            latent_h, latent_w = 60, 104  # 官方 480x832 全分辨率

        env_info = _detect_env_info(device, args.minwm_dir)
        print(f"[INFO] 环境信息: {json.dumps(env_info, ensure_ascii=False)}", flush=True)
        if env_info["active_attention_backend"] == "sdpa_fallback":
            print("[WARN] 当前无 flash-attn 预编译包，已显式回退至 PyTorch 原生 SDPA。", flush=True)

        args.output_dir.mkdir(parents=True, exist_ok=True)

        prope_audit: dict[str, Any] | None = None
        if args.dry_run_cpu:
            model, text_encoder, vae, adapter, sampler = _build_dry_run_components(device, dtype)
        else:
            base_dir, stage_ckpt = _download_checkpoints(args.ckpt_dir, args.skip_download)
            model, text_encoder, vae, adapter, sampler, prope_audit = _load_real_components(
                base_dir, stage_ckpt, device, dtype
            )
            print(f"[INFO] PRoPE (prope_o) 权重校验通过: {json.dumps(prope_audit, ensure_ascii=False)}", flush=True)

        # 一次性编码全部选中场景的文本，并立即将 T5 卸载回 CPU
        prompts_map = {name: SCENARIOS[name].prompt for name in selected_names}
        encoded_conds, t5_peak_gib = _encode_prompts_with_offload(
            text_encoder, prompts_map, device=device, dtype=dtype, dry_run_cpu=args.dry_run_cpu
        )
        print(f"[INFO] 全部 {len(selected_names)} 个场景文本编码完成，T5 峰值显存={t5_peak_gib} GiB（已卸载回 CPU）", flush=True)

        scenario_results: list[dict[str, Any]] = []
        for name in selected_names:
            sc = SCENARIOS[name]
            print(f"\n[INFO] ===== 开始压测场景: {sc.name} ({sc.title}) =====", flush=True)
            res = _run_single_scenario(
                scenario=sc,
                model=model,
                vae=vae,
                adapter=adapter,
                sampler=sampler,
                cond_cpu=encoded_conds[name],
                device=device,
                dtype=dtype,
                latent_h=latent_h,
                latent_w=latent_w,
                vae_chunk_frames=args.vae_chunk_frames,
                fps=args.fps,
                seed=args.seed,
                output_dir=args.output_dir,
                dry_run_cpu=args.dry_run_cpu,
            )
            scenario_results.append(res)

        report = {
            "environment": env_info,
            "dry_run_cpu": bool(args.dry_run_cpu),
            "seed": args.seed,
            "fps": args.fps,
            "vae_chunk_frames": args.vae_chunk_frames,
            "t5_peak_mem_gib": t5_peak_gib,
            "prope_o_audit": prope_audit,
            "scenarios": scenario_results,
        }

        metrics_json_path = args.output_dir / "stress_metrics.json"
        with open(metrics_json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        summary_md_path = args.output_dir / "stress_summary.md"
        summary_md_path.write_text(_render_markdown_summary(report), encoding="utf-8")

        print(f"\n[INFO] Phase 4 全部压测完成！报告已写入:\n  - {metrics_json_path}\n  - {summary_md_path}", flush=True)
    except Exception:
        exit_code = 1
        raise
    finally:
        if args.output_dir.exists():
            _sync_outputs(args.output_dir, args.drive_out)
        _maybe_unassign(args.auto_unassign)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
