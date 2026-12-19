#!/usr/bin/env python3
"""Phase 6 单变量消融实验 exp01b_rope_remapped_sink：Attention Sink (SINK_FRAMES=1) + 动态时间 RoPE 重映射。

设计目的（严格单变量对照 exp01_attn_sink）：
1. 完整保留 exp01_attn_sink 的原生 sink_size=1 双套缓存锁步保留框架（总槽位严格维持 20 帧，
   prope_kv_cache["k"/"v"] 与 kv_cache["v"] 槽位 0 原样不动）；
2. 仅改变唯一变量：在 BLK00 clean refresh 后，对 30 层第 0 帧的原始 kv_cache["k"]（t_src=0）
   做只读 GPU 快照（约 137 MiB，避免跨 PCIe 降速；每次新考题 on_cache_init 彻底释放）；
3. 当进入驱逐期（f_end > local_attn_size，即实跑 BLK05..BLK08，f_start=20,24,28,32）时，
   在每块 on_before_block（全部 4 步去噪与刷新前）将槽位 0 的 kv_cache["k"][..., :t_real_dim]
   从原始 t_src=0 快照一次性乘以相位差 freqs_T[t_dst] * conj(freqs_T[0])，其中
   t_dst = f_start - (local_attn_size - num_frame_per_block)（实跑依次为 4, 8, 12, 16），
   紧接滚动历史最老帧（5, 9, 13, 17），实现窗口内 16 帧历史时间索引单调连续、零碰撞、
   Δt ∈ [16, 19] 全程不越界且无累乘舍入漂移。
"""

from __future__ import annotations

import gc
import time
from typing import Any

import torch
import torch.nn as nn

SINK_FRAMES: int = 1
SUPPORTED_VARIANTS = {"exp01b_rope_remapped_sink"}


def get_time_rope_dims(head_dim: int) -> tuple[int, int]:
    """返回对齐 rope.py:L94-L95 的时间维复数通道数与实数通道数（head_dim=128 -> 22, 44）。"""
    c = head_dim // 2
    t_complex_dim = c - 2 * (c // 3)
    return t_complex_dim, t_complex_dim * 2


def remap_sink_key_from_t0(
    k_t0_snapshot: torch.Tensor,
    freqs: torch.Tensor,
    t_dst: int,
) -> torch.Tensor:
    """从原始 t_src=0 快照一次性将时间通道重映射到 t_dst（零累乘漂移，后 84 维 H/W 原样不动）。"""
    if t_dst == 0:
        return k_t0_snapshot.clone()

    head_dim = int(k_t0_snapshot.shape[-1])
    t_complex_dim, t_real_dim = get_time_rope_dims(head_dim)
    freqs_t = freqs[:, :t_complex_dim]  # [max_len, t_complex_dim], complex128
    if t_dst < 0 or t_dst >= freqs_t.shape[0]:
        raise ValueError(f"[ERROR] RoPE 目标帧号越界: t_dst={t_dst}, max={freqs_t.shape[0]}")

    # 显式使用 freqs_T[t_dst] * conj(freqs_T[0]) 与 exp02 公式严格同源
    delta_phase = (freqs_t[t_dst] * torch.conj(freqs_t[0])).to(device=k_t0_snapshot.device)
    k_out = k_t0_snapshot.clone()
    k_t_real = k_out[..., :t_real_dim].to(torch.float64).reshape(*k_out.shape[:-1], t_complex_dim, 2)
    k_t_complex = torch.view_as_complex(k_t_real)
    k_t_remapped = torch.view_as_real(
        k_t_complex * delta_phase.view(*([1] * (k_t_complex.ndim - 1)), t_complex_dim)
    ).flatten(-2)
    k_out[..., :t_real_dim] = k_t_remapped.to(dtype=k_out.dtype)
    return k_out


class _RoPERemappedSinkController:
    """管理 exp01b_rope_remapped_sink 的原生 sink_size=1 锁步、原始快照与动态时间 RoPE 重映射。"""

    def __init__(self, variant_name: str, sink_frames: int = SINK_FRAMES) -> None:
        self.variant_name = variant_name
        self.sink_frames = int(sink_frames)
        if self.sink_frames != 1:
            raise ValueError(f"[ERROR] exp01b_rope_remapped_sink 仅支持 SINK_FRAMES=1，收到 {self.sink_frames}")

        self.patched_layers: int = 0
        self.num_frame_per_block: int = 4

        # 逐考题状态（每次 on_cache_init 彻底清空释放）
        self.case_name: str = ""
        self.num_frames: int = 0
        self.frame_seqlen: int = 0
        self.local_attn_size: int = -1
        self.kv_evict_calls: int = 0
        self.prope_evict_calls: int = 0
        self.evicted_block_starts: set[int] = set()

        # 30 层第 0 帧原始 t_src=0 只读 GPU 快照（约 137 MiB）
        self.orig_sink_kv_k_gpu: list[torch.Tensor] | None = None
        # 层 0 的只读校验基准（用于终检 H/W 空间通道、kv_v 及 prope_k/v 逐比特零漂移）
        self.audit_l0_kv_k_hw: torch.Tensor | None = None
        self.audit_l0_kv_v: torch.Tensor | None = None
        self.audit_l0_prope_kv: tuple[torch.Tensor, torch.Tensor] | None = None

        self.remap_trace: list[str] = []
        self.remap_total_ms: float = 0.0

    def _reset_case_state(self) -> None:
        self.orig_sink_kv_k_gpu = None
        self.audit_l0_kv_k_hw = None
        self.audit_l0_kv_v = None
        self.audit_l0_prope_kv = None
        self.kv_evict_calls = 0
        self.prope_evict_calls = 0
        self.evicted_block_starts = set()
        self.remap_trace = []
        self.remap_total_ms = 0.0
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def on_model_loaded(self, model: nn.Module, env_info: dict[str, Any]) -> None:
        blocks = getattr(model, "blocks", None)
        if blocks is None or len(blocks) == 0:
            raise RuntimeError("[ERROR] 模型缺少 blocks 属性，无法挂载 exp01b_rope_remapped_sink！")

        self.num_frame_per_block = int(getattr(model, "num_frame_per_block", 4))
        model_local_attn = int(getattr(model, "local_attn_size", -1))
        if model_local_attn != -1 and model_local_attn <= self.sink_frames + self.num_frame_per_block:
            raise ValueError(
                f"[ERROR] local_attn_size={model_local_attn} 过小，不足以容纳 "
                f"sink_frames={self.sink_frames} + num_frame_per_block={self.num_frame_per_block}"
            )

        patched = 0
        for layer_idx, blk in enumerate(blocks):
            attn = getattr(blk, "self_attn", None)
            if attn is None or not hasattr(attn, "sink_size"):
                raise RuntimeError(
                    f"[ERROR] 第 {layer_idx} 层缺少 CausalWanSelfAttention.sink_size，无法挂载！"
                )

            attn.sink_size = self.sink_frames

            if not getattr(attn, "_exp01b_rope_sink_patched", False):
                orig_forward = attn.forward

                def _make_wrapped_forward(
                    _attn: nn.Module,
                    _orig_forward: Any,
                    _controller: _RoPERemappedSinkController,
                ):
                    def _wrapped_forward(
                        x,
                        seq_lens,
                        grid_sizes,
                        freqs,
                        block_mask,
                        kv_cache=None,
                        current_start=0,
                        cache_start=None,
                        viewmats=None,
                        Ks=None,
                        prope_kv_cache=None,
                    ):
                        if kv_cache is not None and _attn.local_attn_size != -1:
                            if int(_attn.sink_size) != _controller.sink_frames:
                                raise RuntimeError(
                                    f"[ERROR] 运行期检测到 sink_size 被篡改为 {_attn.sink_size}，"
                                    f"预期 {_controller.sink_frames}！"
                                )
                            num_new = int(x.shape[1])
                            current_end = int(current_start) + num_new
                            kv_size = int(kv_cache["k"].shape[1])
                            if (
                                current_end > int(kv_cache["global_end_index"].item())
                                and num_new + int(kv_cache["local_end_index"].item()) > kv_size
                            ):
                                _controller.kv_evict_calls += 1
                                if _controller.frame_seqlen > 0:
                                    _controller.evicted_block_starts.add(
                                        int(current_start) // _controller.frame_seqlen
                                    )

                            prope_enabled = (
                                viewmats is not None
                                and hasattr(_attn, "prope_o")
                                and prope_kv_cache is not None
                            )
                            if prope_enabled:
                                pc_size = int(prope_kv_cache["k"].shape[1])
                                if (
                                    current_end > int(prope_kv_cache["global_end_index"].item())
                                    and num_new + int(prope_kv_cache["local_end_index"].item()) > pc_size
                                ):
                                    _controller.prope_evict_calls += 1

                        return _orig_forward(
                            x,
                            seq_lens,
                            grid_sizes,
                            freqs,
                            block_mask,
                            kv_cache=kv_cache,
                            current_start=current_start,
                            cache_start=cache_start,
                            viewmats=viewmats,
                            Ks=Ks,
                            prope_kv_cache=prope_kv_cache,
                        )

                    return _wrapped_forward

                attn.forward = _make_wrapped_forward(attn, orig_forward, self)
                attn._exp01b_rope_sink_patched = True
            patched += 1

        self.patched_layers = patched
        print(
            f"[EXP01B_ROPE_REMAPPED_SINK] 已零侵入挂载至 {patched} 层 CausalWanSelfAttention | "
            f"sink_frames={self.sink_frames} | local_attn_size={model_local_attn} | "
            f"backend={env_info.get('active_attention_backend', 'unknown')}",
            flush=True,
        )

    def on_cache_init(
        self,
        cache: dict[str, Any],
        model: nn.Module,
        ctx: dict[str, Any],
    ) -> None:
        self._reset_case_state()
        self.case_name = str(ctx.get("case_name", "unknown"))
        self.num_frames = int(ctx.get("num_frames", 0))
        self.frame_seqlen = int(ctx.get("frame_seqlen", 0))
        self.local_attn_size = int(ctx.get("local_attn_size", -1))

        kv_cache = cache.get("kv_cache")
        if not kv_cache:
            raise RuntimeError(f"[ERROR] 考题 {self.case_name} 初始化的 kv_cache 为空！")

        expected_tokens = (
            self.local_attn_size * self.frame_seqlen
            if self.local_attn_size != -1
            else self.num_frames * self.frame_seqlen
        )
        if int(kv_cache[0]["k"].shape[1]) != expected_tokens:
            raise RuntimeError(
                f"[ERROR] 考题 {self.case_name} KV Cache 总槽位异常: "
                f"actual={int(kv_cache[0]['k'].shape[1])}, expected={expected_tokens}"
            )

        for blk in model.blocks:
            if int(blk.self_attn.max_attention_size) < expected_tokens:
                blk.self_attn.max_attention_size = expected_tokens

    def on_before_block(
        self,
        block_idx: int,
        cache: dict[str, Any],
        meta: dict[str, Any],
        model: nn.Module,
    ) -> None:
        if self.local_attn_size == -1:
            return

        f_start = int(meta["f_start"])
        f_end = int(meta["f_end"])
        history_span = self.local_attn_size - self.num_frame_per_block  # 实跑=16，dry-run=4
        # 未触发驱逐前（f_start <= history_span，即实跑 <= 16），槽位 0 保持 t_dst=0 不动
        if f_end <= self.local_attn_size or f_start <= history_span:
            return

        if self.orig_sink_kv_k_gpu is None:
            raise RuntimeError(f"[ERROR] 考题 {self.case_name} BLK{block_idx:02d} 缺少 BLK00 原始 t_src=0 快照！")

        t_dst = f_start - history_span  # 实跑: BLK05->4, BLK06->8, BLK07->12, BLK08->16
        sink_tokens = self.sink_frames * self.frame_seqlen
        kv_cache = cache["kv_cache"]
        device = kv_cache[0]["k"].device
        if model.freqs.device != device:
            model.freqs = model.freqs.to(device)

        t0 = time.perf_counter()
        for l in range(self.patched_layers):
            k_remapped = remap_sink_key_from_t0(self.orig_sink_kv_k_gpu[l], model.freqs, t_dst=t_dst)
            kv_cache[l]["k"][:, :sink_tokens].copy_(k_remapped)
        self.remap_total_ms += (time.perf_counter() - t0) * 1000.0
        self.remap_trace.append(f"BLK{block_idx:02d}(f{f_start}..{f_end-1}):0->{t_dst}")

    def on_after_block(
        self,
        block_idx: int,
        clean: torch.Tensor,
        cache: dict[str, Any],
        meta: dict[str, Any],
        model: nn.Module,
    ) -> None:
        sink_tokens = self.sink_frames * self.frame_seqlen
        kv_cache = cache["kv_cache"]
        prope_cache = cache.get("prope_kv_cache")

        # BLK00 clean refresh 完成后，保存 30 层第 0 帧原始 kv_cache["k"]（t_src=0）只读 GPU 快照
        if block_idx == 0:
            self.orig_sink_kv_k_gpu = [
                kv_cache[l]["k"][:, :sink_tokens].detach().clone() for l in range(self.patched_layers)
            ]
            _, t_real_dim = get_time_rope_dims(int(kv_cache[0]["k"].shape[-1]))
            self.audit_l0_kv_k_hw = kv_cache[0]["k"][:, :sink_tokens, :, t_real_dim:].detach().clone().cpu()
            self.audit_l0_kv_v = kv_cache[0]["v"][:, :sink_tokens].detach().clone().cpu()
            if prope_cache is not None:
                self.audit_l0_prope_kv = (
                    prope_cache[0]["k"][:, :sink_tokens].detach().clone().cpu(),
                    prope_cache[0]["v"][:, :sink_tokens].detach().clone().cpu(),
                )

        # 考题末块完成后执行完整自证校验并打印摘要，同时释放本考题 GPU 快照
        f_end = int(meta.get("f_end", 0))
        if self.num_frames > 0 and f_end >= self.num_frames:
            expected_evict_blocks = (
                max(0, (self.num_frames - self.local_attn_size) // self.num_frame_per_block)
                if self.local_attn_size != -1
                else 0
            )
            expected_layer_calls = expected_evict_blocks * self.patched_layers

            if expected_layer_calls > 0 and self.kv_evict_calls != expected_layer_calls:
                raise RuntimeError(
                    f"[ERROR] 考题 {self.case_name} 自证失败：预期拦截 {expected_layer_calls} 次 "
                    f"kv_cache sink 驱逐，实际仅拦截 {self.kv_evict_calls} 次！"
                )
            if prope_cache is not None and self.prope_evict_calls != self.kv_evict_calls:
                raise RuntimeError(
                    f"[ERROR] 考题 {self.case_name} 自证失败：prope_kv_cache 驱逐次数 "
                    f"({self.prope_evict_calls}) != kv_cache 驱逐次数 ({self.kv_evict_calls})！"
                )
            if len(self.remap_trace) != expected_evict_blocks:
                raise RuntimeError(
                    f"[ERROR] 考题 {self.case_name} 自证失败：预期执行 {expected_evict_blocks} 次 "
                    f"RoPE 重映射，实际执行 {len(self.remap_trace)} 次！"
                )

            # 校验：后 84 维 H/W 空间通道、kv_v 及 prope_kv_cache 槽位 0 逐比特零漂移
            _, t_real_dim = get_time_rope_dims(int(kv_cache[0]["k"].shape[-1]))
            hw_diff = float(
                (kv_cache[0]["k"][:, :sink_tokens, :, t_real_dim:].detach().cpu() - self.audit_l0_kv_k_hw)
                .abs()
                .max()
                .item()
            )
            kv_v_diff = float(
                (kv_cache[0]["v"][:, :sink_tokens].detach().cpu() - self.audit_l0_kv_v)
                .abs()
                .max()
                .item()
            )
            if hw_diff > 0.0 or kv_v_diff > 0.0:
                raise RuntimeError(
                    f"[ERROR] 考题 {self.case_name} 自证失败：槽位 0 H/W 空间通道或 V 被意外修改！"
                    f"hw_diff={hw_diff}, kv_v_diff={kv_v_diff}"
                )

            prope_status = "disabled"
            if prope_cache is not None and self.audit_l0_prope_kv is not None:
                pk_diff = float(
                    (prope_cache[0]["k"][:, :sink_tokens].detach().cpu() - self.audit_l0_prope_kv[0])
                    .abs()
                    .max()
                    .item()
                )
                pv_diff = float(
                    (prope_cache[0]["v"][:, :sink_tokens].detach().cpu() - self.audit_l0_prope_kv[1])
                    .abs()
                    .max()
                    .item()
                )
                if pk_diff > 0.0 or pv_diff > 0.0:
                    raise RuntimeError(
                        f"[ERROR] 考题 {self.case_name} 自证失败：prope_kv_cache 槽位 0 被覆写！"
                        f"pk_diff={pk_diff}, pv_diff={pv_diff}"
                    )
                prope_status = f"PASS(lockstep_calls={self.prope_evict_calls}, max_diff=({pk_diff:.1f},{pv_diff:.1f}))"

            total_slots_frames = int(kv_cache[0]["k"].shape[1]) // max(1, self.frame_seqlen)
            print(
                f"[EXP01B_ROPE_REMAPPED_SINK] 考题={self.case_name} 自证通过 | "
                f"sink_eviction_steps={expected_evict_blocks} (layer_calls={self.kv_evict_calls}) | "
                f"remap_trace=[{', '.join(self.remap_trace)}] | "
                f"from_orig_t0_snapshot=True (无累积误差, remap_ms={self.remap_total_ms:.2f}ms) | "
                f"total_slots={total_slots_frames}f | "
                f"slot0_audit(hw_diff={hw_diff:.1f}, kv_v_diff={kv_v_diff:.1f}, prope={prope_status})",
                flush=True,
            )

            # 考题结束立即释放 30 层只读 GPU 快照，避免残留占显存
            self.orig_sink_kv_k_gpu = None


def build_variant_hooks(variant_name: str) -> dict[str, Any]:
    """run_eval.py --variant-plugin 标准入口。"""
    if variant_name not in SUPPORTED_VARIANTS:
        raise ValueError(
            f"[ERROR] exp01b_rope_remapped_sink.py 仅支持变体 {sorted(SUPPORTED_VARIANTS)}，收到: {variant_name}"
        )
    controller = _RoPERemappedSinkController(variant_name=variant_name, sink_frames=SINK_FRAMES)
    return {
        "name": variant_name,
        "description": (
            "Phase 6 exp01b: Attention Sink (SINK_FRAMES=1) + 原始 t=0 快照动态时间 RoPE 重映射 "
            "(t_dst=f_start-16, Δt∈[16,19] 零累积误差)"
        ),
        "on_model_loaded": controller.on_model_loaded,
        "on_cache_init": controller.on_cache_init,
        "on_before_block": controller.on_before_block,
        "on_after_block": controller.on_after_block,
    }
