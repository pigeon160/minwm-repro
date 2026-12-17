"""硬不变量测试 1：因果性（Causality）验证。

验证目标（严格覆盖 flex_attention + BlockMask 训练路径与 kv_cache 推理路径）:
1. 视频隐变量因果性：保持前 t 个 chunk 不变，扰动第 t+1 chunk 的视频输入，
   断言前 t 个 chunk 输出最大绝对误差严格为 0.0，且第 t+1 chunk 输出发生显著变化（防止假通过）。
2. PRoPE 相机/动作条件因果性：保持视频输入和前 t 个 chunk 相机位姿不变，扰动第 t+1 chunk
   的相机外参 viewmats 与内参 Ks，断言前 t 个 chunk 输出最大绝对误差严格为 0.0，
   且第 t+1 chunk 输出发生显著变化。
"""

from __future__ import annotations

import torch

from conftest import make_camera_inputs, make_toy_causal_wan21
from minwm.modeling.wan21.adapter import Wan21Adapter


def _run_ar_kv_cache_rollout(
    model,
    adapter: Wan21Adapter,
    noisy_video: torch.Tensor,
    clean_video: torch.Tensor,
    timesteps: torch.Tensor,
    context: list[torch.Tensor],
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    num_frame_per_block: int,
) -> torch.Tensor:
    """使用真实 Wan21Adapter + CausalWan21Model 逐 chunk 运行 KV-Cache 因果前向。"""
    B, F, C, H, W = noisy_video.shape
    frame_seqlen = (H // model.patch_size[1]) * (W // model.patch_size[2])
    seq_len = F * frame_seqlen
    cond = {"context": context}

    cache = adapter.rollout_init_cache(
        model,
        batch_size=B,
        num_frames=F,
        frame_seqlen=frame_seqlen,
        seq_len=seq_len,
        dtype=noisy_video.dtype,
        device=noisy_video.device,
        cond=cond,
        use_prope_cache=True,
        use_local_window=False,
    )

    outputs = []
    num_blocks = F // num_frame_per_block
    for block_idx in range(num_blocks):
        f_start = block_idx * num_frame_per_block
        f_end = f_start + num_frame_per_block
        meta = {
            "seq_len": seq_len,
            "current_start": f_start * frame_seqlen,
            "cache_start": f_start * frame_seqlen,
        }
        out_blk = adapter.rollout_forward(
            model,
            noisy_block=noisy_video[:, f_start:f_end],
            timestep=timesteps[:, f_start:f_end],
            cache=cache,
            cond=cond,
            meta=meta,
            viewmats=viewmats[:, f_start:f_end],
            Ks=Ks[:, f_start:f_end],
        )
        outputs.append(out_blk)
        adapter.rollout_refresh_cache(
            model,
            clean_block=clean_video[:, f_start:f_end],
            cache=cache,
            cond=cond,
            meta=meta,
            viewmats=viewmats[:, f_start:f_end],
            Ks=Ks[:, f_start:f_end],
        )
    return torch.cat(outputs, dim=1)


def _make_inputs(B: int = 1, F: int = 8, C: int = 4, H: int = 8, W: int = 8, text_len: int = 8, text_dim: int = 32):
    gen = torch.Generator().manual_seed(123)
    clean = torch.randn(B, F, C, H, W, generator=gen, dtype=torch.float32)
    noisy = torch.randn(B, F, C, H, W, generator=gen, dtype=torch.float32)
    # 块内共享时间步，贴近真实 AR 训练与推理
    t = torch.tensor([[800.0, 800.0, 600.0, 600.0, 400.0, 400.0, 200.0, 200.0]], dtype=torch.float32)
    context = [torch.randn(text_len, text_dim, generator=gen, dtype=torch.float32) for _ in range(B)]
    viewmats, Ks = make_camera_inputs(B, F, seed=17, dtype=torch.float32)
    return clean, noisy, t, context, viewmats, Ks


@torch.no_grad()
def test_train_flex_attention_video_causality():
    """训练路径（flex_attention + Teacher-Forcing BlockMask）：扰动未来 chunk 视频隐变量，前 t chunk 误差严格为 0。"""
    num_frame_per_block = 2
    t_chunks = 2  # 前 2 个 chunk（帧 0..3）保持不变
    split_frame = t_chunks * num_frame_per_block

    model = make_toy_causal_wan21(num_frame_per_block=num_frame_per_block, use_prope=True).eval()
    adapter = Wan21Adapter(causal=True, text_len=8, text_dim=32, dtype="float32")
    clean, noisy, t, context, viewmats, Ks = _make_inputs()

    out_base = adapter.denoise(
        model,
        noisy=noisy,
        timestep=t,
        context=context,
        clean=clean,
        viewmats=viewmats,
        Ks=Ks,
    )

    gen = torch.Generator().manual_seed(999)
    noisy_pert = noisy.clone()
    clean_pert = clean.clone()
    noisy_pert[:, split_frame:] += torch.randn_like(noisy_pert[:, split_frame:]) * 5.0
    clean_pert[:, split_frame:] += torch.randn(
        clean_pert[:, split_frame:].shape, generator=gen, dtype=clean_pert.dtype
    ) * 5.0

    out_pert = adapter.denoise(
        model,
        noisy=noisy_pert,
        timestep=t,
        context=context,
        clean=clean_pert,
        viewmats=viewmats,
        Ks=Ks,
    )

    past_err = (out_base[:, :split_frame] - out_pert[:, :split_frame]).abs().max().item()
    future_diff = (out_base[:, split_frame:] - out_pert[:, split_frame:]).abs().max().item()
    assert past_err == 0.0, f"训练路径视频隐变量存在未来泄露！前 {t_chunks} 个 chunk max_abs_err={past_err}"
    assert future_diff > 1e-3, f"扰动未生效（防假通过失败）：future_diff={future_diff}"


@torch.no_grad()
def test_train_flex_attention_prope_camera_causality():
    """训练路径（flex_attention + Teacher-Forcing BlockMask）：扰动未来 chunk 相机位姿，前 t chunk 误差严格为 0。"""
    num_frame_per_block = 2
    t_chunks = 2
    split_frame = t_chunks * num_frame_per_block

    model = make_toy_causal_wan21(num_frame_per_block=num_frame_per_block, use_prope=True).eval()
    adapter = Wan21Adapter(causal=True, text_len=8, text_dim=32, dtype="float32")
    clean, noisy, t, context, viewmats, Ks = _make_inputs()

    out_base = adapter.denoise(
        model,
        noisy=noisy,
        timestep=t,
        context=context,
        clean=clean,
        viewmats=viewmats,
        Ks=Ks,
    )

    vm_alt, ks_alt = make_camera_inputs(1, 8, seed=2026, dtype=torch.float32)
    vm_pert = viewmats.clone()
    ks_pert = Ks.clone()
    vm_pert[:, split_frame:] = vm_alt[:, split_frame:]
    ks_pert[:, split_frame:] = ks_alt[:, split_frame:]

    out_pert = adapter.denoise(
        model,
        noisy=noisy,
        timestep=t,
        context=context,
        clean=clean,
        viewmats=vm_pert,
        Ks=ks_pert,
    )

    past_err = (out_base[:, :split_frame] - out_pert[:, :split_frame]).abs().max().item()
    future_diff = (out_base[:, split_frame:] - out_pert[:, split_frame:]).abs().max().item()
    assert past_err == 0.0, f"训练路径 PRoPE 相机条件存在未来泄露！前 {t_chunks} 个 chunk max_abs_err={past_err}"
    assert future_diff > 1e-3, f"PRoPE 相机扰动未生效（防假通过失败）：future_diff={future_diff}"


@torch.no_grad()
def test_inference_kv_cache_video_causality():
    """推理路径（KV Cache + PRoPE KV Cache）：扰动未来 chunk 视频隐变量，前 t chunk 误差严格为 0。"""
    num_frame_per_block = 2
    t_chunks = 2
    split_frame = t_chunks * num_frame_per_block

    model = make_toy_causal_wan21(num_frame_per_block=num_frame_per_block, use_prope=True).eval()
    adapter = Wan21Adapter(causal=True, text_len=8, text_dim=32, dtype="float32")
    clean, noisy, t, context, viewmats, Ks = _make_inputs()

    out_base = _run_ar_kv_cache_rollout(
        model, adapter, noisy, clean, t, context, viewmats, Ks, num_frame_per_block
    )

    noisy_pert = noisy.clone()
    clean_pert = clean.clone()
    gen = torch.Generator().manual_seed(777)
    noisy_pert[:, split_frame:] += torch.randn(noisy_pert[:, split_frame:].shape, generator=gen) * 5.0
    clean_pert[:, split_frame:] += torch.randn(clean_pert[:, split_frame:].shape, generator=gen) * 5.0

    out_pert = _run_ar_kv_cache_rollout(
        model, adapter, noisy_pert, clean_pert, t, context, viewmats, Ks, num_frame_per_block
    )

    past_err = (out_base[:, :split_frame] - out_pert[:, :split_frame]).abs().max().item()
    future_diff = (out_base[:, split_frame:] - out_pert[:, split_frame:]).abs().max().item()
    assert past_err == 0.0, f"推理路径视频隐变量存在未来泄露！前 {t_chunks} 个 chunk max_abs_err={past_err}"
    assert future_diff > 1e-3, f"推理路径视频扰动未生效：future_diff={future_diff}"


@torch.no_grad()
def test_inference_kv_cache_prope_camera_causality():
    """推理路径（KV Cache + PRoPE KV Cache）：扰动未来 chunk 相机位姿，前 t chunk 误差严格为 0。"""
    num_frame_per_block = 2
    t_chunks = 2
    split_frame = t_chunks * num_frame_per_block

    model = make_toy_causal_wan21(num_frame_per_block=num_frame_per_block, use_prope=True).eval()
    adapter = Wan21Adapter(causal=True, text_len=8, text_dim=32, dtype="float32")
    clean, noisy, t, context, viewmats, Ks = _make_inputs()

    out_base = _run_ar_kv_cache_rollout(
        model, adapter, noisy, clean, t, context, viewmats, Ks, num_frame_per_block
    )

    vm_alt, ks_alt = make_camera_inputs(1, 8, seed=3033, dtype=torch.float32)
    vm_pert = viewmats.clone()
    ks_pert = Ks.clone()
    vm_pert[:, split_frame:] = vm_alt[:, split_frame:]
    ks_pert[:, split_frame:] = ks_alt[:, split_frame:]

    out_pert = _run_ar_kv_cache_rollout(
        model, adapter, noisy, clean, t, context, vm_pert, ks_pert, num_frame_per_block
    )

    past_err = (out_base[:, :split_frame] - out_pert[:, :split_frame]).abs().max().item()
    future_diff = (out_base[:, split_frame:] - out_pert[:, split_frame:]).abs().max().item()
    assert past_err == 0.0, f"推理路径 PRoPE 相机条件存在未来泄露！前 {t_chunks} 个 chunk max_abs_err={past_err}"
    assert future_diff > 1e-3, f"推理路径 PRoPE 相机扰动未生效：future_diff={future_diff}"
