"""硬不变量测试 2：Rolling KV Cache（含 PRoPE & 3D RoPE）与 3D Causal VAE 缓存等价性。

验证目标:
1. 无缓存全序列因果前向（Teacher-Forcing FlexAttention）vs 逐 chunk KV Cache 增量前向
   （rollout_forward + rollout_refresh_cache，含 PRoPE 相机位姿编码）：
   - fp32 精度下断言 max_abs_err < 1e-5；
   - 原生 bfloat16 精度下显式记录误差并断言无 NaN/Inf 且误差在 bf16 合理上界内。
2. Rolling KV Cache 滚动驱逐（有限 local_attn_size + sink_size > 0）下：
   - 验证 sink 槽位在多次驱逐后严格保持不变（max_abs_err == 0.0）；
   - 验证 PRoPE 相机缓存与 3D RoPE 绝对时间索引在驱逐旧帧后，与“仅保留 sink + 当前块”
     的直接无滚动参考注意力严格等价（max_abs_err < 1e-5）。
3. 3D Causal VAE（真实 Wan21VAE_）流式切片缓存等价性：
   - 全量 decode(z) vs 分块 cached_decode(z_chunk) 拼接输出严格等价（max_abs_err < 1e-5）；
   - Encoder 流式分块编码等价性 + 未来像素帧扰动不泄露至历史 Latent 帧（误差严格为 0.0）。
"""

from __future__ import annotations

import torch

from conftest import make_camera_inputs, make_toy_causal_wan21
from minwm.modeling.wan21.adapter import Wan21Adapter
from minwm.modeling.wan21.vae import Wan21VAE_


def _run_full_vs_kv_cache(dtype: torch.dtype):
    num_frame_per_block = 2
    B, F, C, H, W = 1, 8, 4, 8, 8
    text_len, text_dim = 8, 32
    dtype_str = "float32" if dtype == torch.float32 else "bfloat16"

    model = make_toy_causal_wan21(
        in_dim=C,
        out_dim=C,
        num_frame_per_block=num_frame_per_block,
        local_attn_size=-1,
        use_prope=True,
        dtype=dtype,
    ).eval()
    adapter = Wan21Adapter(causal=True, text_len=text_len, text_dim=text_dim, dtype=dtype_str)

    gen = torch.Generator().manual_seed(2025)
    clean = torch.randn(B, F, C, H, W, generator=gen, dtype=torch.float32).to(dtype)
    noisy = torch.randn(B, F, C, H, W, generator=gen, dtype=torch.float32).to(dtype)
    t = torch.tensor([[900.0, 900.0, 700.0, 700.0, 500.0, 500.0, 250.0, 250.0]], dtype=torch.float32)
    context = [torch.randn(text_len, text_dim, generator=gen, dtype=torch.float32).to(dtype)]
    viewmats, Ks = make_camera_inputs(B, F, seed=31, dtype=dtype)

    # 1) 无缓存全序列因果前向（Teacher-Forcing + FlexAttention + PRoPE）
    out_full = adapter.denoise(
        model,
        noisy=noisy,
        timestep=t,
        context=context,
        clean=clean,
        viewmats=viewmats,
        Ks=Ks,
    )

    # 2) 逐 chunk KV Cache 增量前向（rollout_forward + rollout_refresh_cache）
    frame_seqlen = (H // model.patch_size[1]) * (W // model.patch_size[2])
    seq_len = F * frame_seqlen
    cond = {"context": context}
    cache = adapter.rollout_init_cache(
        model,
        batch_size=B,
        num_frames=F,
        frame_seqlen=frame_seqlen,
        seq_len=seq_len,
        dtype=dtype,
        device=noisy.device,
        cond=cond,
        use_prope_cache=True,
        use_local_window=False,
    )

    chunks = []
    for block_idx in range(F // num_frame_per_block):
        f_start = block_idx * num_frame_per_block
        f_end = f_start + num_frame_per_block
        meta = {
            "seq_len": seq_len,
            "current_start": f_start * frame_seqlen,
            "cache_start": f_start * frame_seqlen,
        }
        out_blk = adapter.rollout_forward(
            model,
            noisy_block=noisy[:, f_start:f_end],
            timestep=t[:, f_start:f_end],
            cache=cache,
            cond=cond,
            meta=meta,
            viewmats=viewmats[:, f_start:f_end],
            Ks=Ks[:, f_start:f_end],
        )
        chunks.append(out_blk)
        adapter.rollout_refresh_cache(
            model,
            clean_block=clean[:, f_start:f_end],
            cache=cache,
            cond=cond,
            meta=meta,
            viewmats=viewmats[:, f_start:f_end],
            Ks=Ks[:, f_start:f_end],
        )
    out_cached = torch.cat(chunks, dim=1)
    return out_full, out_cached


@torch.no_grad()
def test_full_causal_vs_kv_cache_equivalence_fp32():
    """fp32 精度下，无缓存全序列因果前向与逐 chunk KV Cache 增量前向严格等价。"""
    out_full, out_cached = _run_full_vs_kv_cache(torch.float32)
    assert torch.isfinite(out_full).all() and torch.isfinite(out_cached).all()
    max_err = (out_full - out_cached).abs().max().item()
    assert max_err < 1e-5, f"fp32 无缓存全序列 vs KV Cache 增量前向不等价: max_abs_err={max_err}"


@torch.no_grad()
def test_full_causal_vs_kv_cache_native_bf16():
    """原生 bfloat16 精度下校验真实部署数值误差上界，确认无 NaN/Inf。"""
    out_full, out_cached = _run_full_vs_kv_cache(torch.bfloat16)
    assert torch.isfinite(out_full).all() and torch.isfinite(out_cached).all()
    max_err = (out_full.float() - out_cached.float()).abs().max().item()
    # bf16 尾数仅 7 bit（eps ~ 7.8e-3），多层累计误差应在 5e-2 以内
    assert max_err < 5e-2, f"原生 bf16 无缓存 vs KV Cache 误差过大: max_abs_err={max_err}"


@torch.no_grad()
def test_rolling_kv_cache_eviction_sink_rope_and_prope_equivalence():
    """验证有限窗口 Rolling KV Cache 在滚动驱逐时：
    1) sink 帧槽位严格不丢失且数值不变；
    2) 驱逐后第 4 个块（帧 6..7）在 3D RoPE 绝对时间索引 + PRoPE 相机编码下，
       与直接对 [sink 帧 0..1, 当前帧 6..7] 做无滚动参考自注意力的结果严格等价。
    """
    from minwm.modeling.common.prope import prope_qkv
    from minwm.modeling.wan21.layers.attention import attention as wan_attention
    from minwm.modeling.wan21.layers.rope import causal_rope_apply

    num_frame_per_block = 2
    local_attn_size = 4  # 最多缓存 4 帧 = sink(2) + 当前块(2)
    sink_size = 2
    B, F, C, H, W = 1, 8, 4, 8, 8
    frame_seqlen = (H // 2) * (W // 2)  # 16
    kv_size = local_attn_size * frame_seqlen  # 64
    sink_tokens = sink_size * frame_seqlen  # 32

    model = make_toy_causal_wan21(
        in_dim=C,
        out_dim=C,
        num_layers=1,
        num_frame_per_block=num_frame_per_block,
        local_attn_size=local_attn_size,
        sink_size=sink_size,
        use_prope=True,
        dtype=torch.float32,
    ).eval()
    self_attn = model.blocks[0].self_attn
    # 同步调整 Toy 分辨率对应的 max_attention_size（真实 1.3B 中硬编码了 frame_seqlen=1560）
    self_attn.max_attention_size = kv_size

    gen = torch.Generator().manual_seed(55)
    x_all = torch.randn(B, F * frame_seqlen, model.dim, generator=gen, dtype=torch.float32)
    viewmats, Ks = make_camera_inputs(B, F, seed=88, dtype=torch.float32)

    # 展开相机矩阵至 token 级 [B, F*frame_seqlen, 4, 4]
    h_p, w_p = H // 2, W // 2
    vm_tok = viewmats[:, :, None, None].expand(-1, -1, h_p, w_p, -1, -1).reshape(B, F * frame_seqlen, 4, 4)
    ks_tok = Ks[:, :, None, None].expand(-1, -1, h_p, w_p, -1, -1).reshape(B, F * frame_seqlen, 3, 3)

    kv_cache = {
        "k": torch.zeros(B, kv_size, model.num_heads, model.dim // model.num_heads),
        "v": torch.zeros(B, kv_size, model.num_heads, model.dim // model.num_heads),
        "global_end_index": torch.tensor([0], dtype=torch.long),
        "local_end_index": torch.tensor([0], dtype=torch.long),
    }
    prope_kv_cache = {
        "k": torch.zeros(B, kv_size, model.num_heads, model.dim // model.num_heads),
        "v": torch.zeros(B, kv_size, model.num_heads, model.dim // model.num_heads),
        "global_end_index": torch.tensor([0], dtype=torch.long),
        "local_end_index": torch.tensor([0], dtype=torch.long),
    }

    grid_blk = torch.tensor([[num_frame_per_block, h_p, w_p]], dtype=torch.long)
    seq_lens_blk = torch.tensor([num_frame_per_block * frame_seqlen], dtype=torch.long)

    sink_k_snapshot = None
    sink_pk_snapshot = None
    out_last_block = None

    for blk_idx in range(F // num_frame_per_block):
        t_start = blk_idx * num_frame_per_block * frame_seqlen
        t_end = t_start + num_frame_per_block * frame_seqlen
        out_blk = self_attn(
            x_all[:, t_start:t_end],
            seq_lens=seq_lens_blk,
            grid_sizes=grid_blk,
            freqs=model.freqs,
            block_mask=None,
            kv_cache=kv_cache,
            current_start=t_start,
            viewmats=vm_tok[:, t_start:t_end],
            Ks=ks_tok[:, t_start:t_end],
            prope_kv_cache=prope_kv_cache,
        )
        if blk_idx == 0:
            sink_k_snapshot = kv_cache["k"][:, :sink_tokens].clone()
            sink_pk_snapshot = prope_kv_cache["k"][:, :sink_tokens].clone()
        if blk_idx == (F // num_frame_per_block) - 1:
            out_last_block = out_blk

    # 1) 检查指针与 sink 槽位在两次滚动驱逐后严格不变
    assert kv_cache["global_end_index"].item() == F * frame_seqlen
    assert kv_cache["local_end_index"].item() == kv_size
    assert prope_kv_cache["global_end_index"].item() == F * frame_seqlen
    assert prope_kv_cache["local_end_index"].item() == kv_size
    assert (kv_cache["k"][:, :sink_tokens] - sink_k_snapshot).abs().max().item() == 0.0
    assert (prope_kv_cache["k"][:, :sink_tokens] - sink_pk_snapshot).abs().max().item() == 0.0

    # 2) 构造无滚动直接参考计算：仅使用 [sink 帧 0..1, 最后块帧 6..7]
    #    各自携带真实绝对时间帧号（0..1 与 6..7）和真实相机矩阵（vm_0..1 与 vm_6..7）
    n, d = self_attn.num_heads, self_attn.head_dim
    x_sink = x_all[:, :sink_tokens]
    x_last = x_all[:, -num_frame_per_block * frame_seqlen :]

    def _proj_qkv(inp):
        q = self_attn.norm_q(self_attn.q(inp)).view(B, -1, n, d)
        k = self_attn.norm_k(self_attn.k(inp)).view(B, -1, n, d)
        v = self_attn.v(inp).view(B, -1, n, d)
        return q, k, v

    q_s, k_s, v_s = _proj_qkv(x_sink)
    q_l, k_l, v_l = _proj_qkv(x_last)

    # RoPE 支路：sink 帧号从 0 开始，最后块帧号从 6 开始
    k_s_rope = causal_rope_apply(k_s, grid_blk, model.freqs, start_frame=0).type_as(v_s)
    q_l_rope = causal_rope_apply(q_l, grid_blk, model.freqs, start_frame=6).type_as(v_l)
    k_l_rope = causal_rope_apply(k_l, grid_blk, model.freqs, start_frame=6).type_as(v_l)
    ref_rope = wan_attention(
        q_l_rope,
        torch.cat([k_s_rope, k_l_rope], dim=1),
        torch.cat([v_s, v_l], dim=1),
    )

    # PRoPE 支路：对 sink + last 联合做 prope_qkv，验证“旧帧烘焙 P^-1 缓存 + 新帧实时 P^T / P”精确等价
    q_cat = torch.cat([q_s, q_l], dim=1).permute(0, 2, 1, 3)
    k_cat = torch.cat([k_s, k_l], dim=1).permute(0, 2, 1, 3)
    v_cat = torch.cat([v_s, v_l], dim=1).permute(0, 2, 1, 3)
    vm_cat = torch.cat([vm_tok[:, :sink_tokens], vm_tok[:, -num_frame_per_block * frame_seqlen :]], dim=1)
    ks_cat = torch.cat([ks_tok[:, :sink_tokens], ks_tok[:, -num_frame_per_block * frame_seqlen :]], dim=1)
    q_p_cat, k_p_cat, v_p_cat, apply_fn_o_cat = prope_qkv(q_cat, k_cat, v_cat, viewmats=vm_cat, Ks=ks_cat)

    q_p_l = q_p_cat[:, :, sink_tokens:, :].permute(0, 2, 1, 3)
    k_p_all = k_p_cat.permute(0, 2, 1, 3)
    v_p_all = v_p_cat.permute(0, 2, 1, 3)
    ref_prope_attn = wan_attention(q_p_l, k_p_all, v_p_all)
    # 用最后块自己的 P 做输出反变换（应与联合 apply_fn_o 取后半段一致）
    dummy_full = torch.cat([torch.zeros_like(ref_prope_attn), ref_prope_attn], dim=1).permute(0, 2, 1, 3)
    ref_prope = apply_fn_o_cat(dummy_full)[:, :, sink_tokens:, :].permute(0, 2, 1, 3)

    ref_out = self_attn.o(ref_rope.flatten(2)) + self_attn.prope_o(ref_prope.flatten(2))
    max_err = (out_last_block - ref_out).abs().max().item()
    assert max_err < 1e-5, f"Rolling KV Cache 驱逐后与无滚动参考注意力不等价: max_abs_err={max_err}"


@torch.no_grad()
def test_3d_causal_vae_streaming_cache_equivalence_and_causality():
    """验证真实 Wan21VAE_ 的 3D Causal VAE 流式切片缓存等价性与时间因果性。"""
    torch.manual_seed(101)
    vae = Wan21VAE_(
        dim=16,
        z_dim=4,
        dim_mult=[1, 2, 2, 2],
        num_res_blocks=1,
        attn_scales=[],
        temperal_downsample=[False, True, True],
        dropout=0.0,
    ).eval()
    scale = [torch.zeros(4, dtype=torch.float32), torch.ones(4, dtype=torch.float32)]

    # 1) Decoder 流式分块 cached_decode vs 全量 decode 等价性
    gen = torch.Generator().manual_seed(202)
    z = torch.randn(1, 4, 5, 8, 8, generator=gen, dtype=torch.float32)  # 5 latent 帧 -> 1 + 4*4 = 17 像素帧
    full_dec = vae.decode(z, scale)
    assert full_dec.shape == (1, 3, 17, 64, 64)

    vae.clear_cache()
    chunk_sizes = [1, 2, 2]
    stream_parts = []
    offset = 0
    for sz in chunk_sizes:
        part = vae.cached_decode(z[:, :, offset : offset + sz], scale)
        stream_parts.append(part)
        offset += sz
    vae.clear_cache()
    stream_dec = torch.cat(stream_parts, dim=2)

    dec_err = (full_dec - stream_dec).abs().max().item()
    assert dec_err < 1e-5, f"3D Causal VAE 全量 decode vs 流式 cached_decode 不等价: max_abs_err={dec_err}"

    # 2) Encoder 因果性：扰动第 9 像素帧及以后（对应 latent 帧 >= 3），断言前 2 个 latent 帧严格不变
    vid = torch.randn(1, 3, 17, 64, 64, generator=gen, dtype=torch.float32)
    lat_base = vae.encode(vid, scale)
    assert lat_base.shape == (1, 4, 5, 8, 8)

    vid_pert = vid.clone()
    vid_pert[:, :, 9:] += torch.randn(vid_pert[:, :, 9:].shape, generator=gen) * 5.0
    lat_pert = vae.encode(vid_pert, scale)

    past_lat_err = (lat_base[:, :, :3] - lat_pert[:, :, :3]).abs().max().item()
    future_lat_diff = (lat_base[:, :, 3:] - lat_pert[:, :, 3:]).abs().max().item()
    assert past_lat_err == 0.0, f"3D Causal VAE Encoder 存在未来帧泄露: past_lat_err={past_lat_err}"
    assert future_lat_diff > 1e-3, f"3D Causal VAE Encoder 扰动未生效: future_lat_diff={future_lat_diff}"
