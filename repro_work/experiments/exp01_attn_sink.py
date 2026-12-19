#!/usr/bin/env python3
"""Phase 6 受控实验 exp01_attn_sink：Attention Sink (SINK_FRAMES=1) 零侵入变体插件。

设计原理（基于只读源码考古 ./minWM/minwm/modeling/wan21/blocks.py & prope.py）：
1. 原始 Stage 3 推理（baseline）将 CausalWanSelfAttention.sink_size 设为 0（causal.py:L113），
   当滚动跨越 local_attn_size=20 latent 帧时，原地左移驱逐最早 4 帧（含第 0 帧视觉锚点），
   导致 F=77~82 驱逐边界出现瞬时锐度骤降与运动 MAE 跳变。
2. 3D RoPE（blocks.py:L330-L335）与 PRoPE 相机射影变换（blocks.py:L205-L216, prope.py:L147-L178）
   均在写入 KV Cache **之前**完成静态烘焙：
   - kv_cache["k"] 存的是已施加绝对时间帧号 RoPE 的 roped_k；
   - prope_kv_cache["k"/"v"] 存的是已左乘 P_s^{-1}（含 viewmats[s] 与 Ks[s]）的 k_p / v_p；
   - 注意力输出闭包 apply_fn_o 仅依赖当前查询块自身的 P_t。
   因此只需将 kv_cache 与 prope_kv_cache 同步执行 SINK_FRAMES=1 的锁步保留，即可在不额外缓存
   viewmats/Ks 且总 KV 槽位严格维持 20 帧（L4 显存零增长）的前提下，永久保留第 0 帧视觉与几何锚点。
3. 本插件通过 run_eval.py --variant-plugin 零侵入挂载，严禁修改 ./minWM/ 与 repro_work/eval/，
   并在每条考题结束时强制执行运行期自证校验（拦截驱逐次数、PRoPE 锁步一致性、首帧槽位逐比特
   零漂移校验与总槽位数校验），杜绝 Hook 未挂上导致静默跑回 baseline。
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

SINK_FRAMES: int = 1
SUPPORTED_VARIANTS = {"exp01_attn_sink"}


class _AttnSinkController:
    """管理 exp01_attn_sink 的运行期 Monkey-Patch、驱逐计数与自证校验。"""

    def __init__(self, variant_name: str, sink_frames: int = SINK_FRAMES) -> None:
        self.variant_name = variant_name
        self.sink_frames = int(sink_frames)
        if self.sink_frames <= 0:
            raise ValueError(f"[ERROR] sink_frames 必须为正整数，收到 {self.sink_frames}")

        self.patched_layers: int = 0
        self.num_frame_per_block: int = 4

        # 逐考题运行期自证状态（每次 on_cache_init 重置）
        self.case_name: str = ""
        self.num_frames: int = 0
        self.frame_seqlen: int = 0
        self.local_attn_size: int = -1
        self.kv_evict_calls: int = 0
        self.prope_evict_calls: int = 0
        self.evicted_block_starts: set[int] = set()
        self.sink_snapshot_kv: tuple[torch.Tensor, torch.Tensor] | None = None
        self.sink_snapshot_prope: tuple[torch.Tensor, torch.Tensor] | None = None

    def on_model_loaded(self, model: nn.Module, env_info: dict[str, Any]) -> None:
        blocks = getattr(model, "blocks", None)
        if blocks is None or len(blocks) == 0:
            raise RuntimeError("[ERROR] 模型缺少 blocks 属性，无法挂载 exp01_attn_sink 插件！")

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

            if not getattr(attn, "_exp01_attn_sink_patched", False):
                orig_forward = attn.forward

                def _make_wrapped_forward(
                    _attn: nn.Module,
                    _orig_forward: Any,
                    _controller: _AttnSinkController,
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
                            kv_will_evict = (
                                current_end > int(kv_cache["global_end_index"].item())
                                and num_new + int(kv_cache["local_end_index"].item()) > kv_size
                            )
                            if kv_will_evict:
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
                                prope_will_evict = (
                                    current_end > int(prope_kv_cache["global_end_index"].item())
                                    and num_new + int(prope_kv_cache["local_end_index"].item()) > pc_size
                                )
                                if prope_will_evict:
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
                attn._exp01_attn_sink_patched = True
            patched += 1

        self.patched_layers = patched
        print(
            f"[EXP01_ATTN_SINK] 已零侵入挂载至 {patched} 层 CausalWanSelfAttention | "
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
        self.case_name = str(ctx.get("case_name", "unknown"))
        self.num_frames = int(ctx.get("num_frames", 0))
        self.frame_seqlen = int(ctx.get("frame_seqlen", 0))
        self.local_attn_size = int(ctx.get("local_attn_size", -1))
        self.kv_evict_calls = 0
        self.prope_evict_calls = 0
        self.evicted_block_starts = set()
        self.sink_snapshot_kv = None
        self.sink_snapshot_prope = None

        kv_cache = cache.get("kv_cache")
        if not kv_cache:
            raise RuntimeError(f"[ERROR] 考题 {self.case_name} 初始化的 kv_cache 为空！")

        expected_tokens = (
            self.local_attn_size * self.frame_seqlen
            if self.local_attn_size != -1
            else self.num_frames * self.frame_seqlen
        )
        actual_kv_tokens = int(kv_cache[0]["k"].shape[1])
        if actual_kv_tokens != expected_tokens:
            raise RuntimeError(
                f"[ERROR] 考题 {self.case_name} KV Cache 总槽位异常：actual={actual_kv_tokens}, "
                f"expected={expected_tokens}（必须严格维持 {self.local_attn_size} 帧零显存增长）"
            )

        prope_kv_cache = cache.get("prope_kv_cache")
        if prope_kv_cache is not None:
            actual_pc_tokens = int(prope_kv_cache[0]["k"].shape[1])
            if actual_pc_tokens != actual_kv_tokens:
                raise RuntimeError(
                    f"[ERROR] 考题 {self.case_name} PRoPE KV Cache 槽位数({actual_pc_tokens})"
                    f"与主 KV Cache({actual_kv_tokens})不一致！"
                )

        # 确保 max_attention_size >= 当前窗口总 token 数，防止 win_start > 0 误截断 sink 槽位
        for blk in model.blocks:
            attn = blk.self_attn
            if int(attn.max_attention_size) < expected_tokens:
                attn.max_attention_size = expected_tokens

    def on_after_block(
        self,
        block_idx: int,
        clean: torch.Tensor,
        cache: dict[str, Any],
        meta: dict[str, Any],
        model: nn.Module,
    ) -> None:
        sink_tokens = self.sink_frames * self.frame_seqlen
        kv0 = cache["kv_cache"][0]
        prope_cache = cache.get("prope_kv_cache")
        pc0 = prope_cache[0] if prope_cache is not None else None

        # 第 0 块 clean refresh 完成后，采样第 0 层的第 0 帧 sink 槽位作为逐比特校验基准
        if block_idx == 0:
            self.sink_snapshot_kv = (
                kv0["k"][:, :sink_tokens].detach().clone().cpu(),
                kv0["v"][:, :sink_tokens].detach().clone().cpu(),
            )
            if pc0 is not None:
                self.sink_snapshot_prope = (
                    pc0["k"][:, :sink_tokens].detach().clone().cpu(),
                    pc0["v"][:, :sink_tokens].detach().clone().cpu(),
                )

        # 考题最后一个块完成后，执行完整运行期自证校验并打印摘要日志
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
                    f"kv_cache sink 驱逐，实际仅拦截 {self.kv_evict_calls} 次（疑似 Hook 未生效）！"
                )
            if pc0 is not None and self.prope_evict_calls != self.kv_evict_calls:
                raise RuntimeError(
                    f"[ERROR] 考题 {self.case_name} 自证失败：prope_kv_cache 驱逐次数 "
                    f"({self.prope_evict_calls}) != kv_cache 驱逐次数 ({self.kv_evict_calls})！"
                )

            if self.sink_snapshot_kv is None:
                raise RuntimeError(f"[ERROR] 考题 {self.case_name} 缺失第 0 块 sink 基准快照！")

            kv_k_diff = float(
                (kv0["k"][:, :sink_tokens].detach().cpu() - self.sink_snapshot_kv[0]).abs().max().item()
            )
            kv_v_diff = float(
                (kv0["v"][:, :sink_tokens].detach().cpu() - self.sink_snapshot_kv[1]).abs().max().item()
            )
            if kv_k_diff > 0.0 or kv_v_diff > 0.0:
                raise RuntimeError(
                    f"[ERROR] 考题 {self.case_name} 自证失败：主 KV Cache sink 槽位被覆写！"
                    f"max_diff=(k={kv_k_diff}, v={kv_v_diff})"
                )

            prope_diff_str = "disabled"
            prope_sync_desc = "未使用PRoPE缓存"
            if pc0 is not None and self.sink_snapshot_prope is not None:
                pk_diff = float(
                    (pc0["k"][:, :sink_tokens].detach().cpu() - self.sink_snapshot_prope[0])
                    .abs()
                    .max()
                    .item()
                )
                pv_diff = float(
                    (pc0["v"][:, :sink_tokens].detach().cpu() - self.sink_snapshot_prope[1])
                    .abs()
                    .max()
                    .item()
                )
                if pk_diff > 0.0 or pv_diff > 0.0:
                    raise RuntimeError(
                        f"[ERROR] 考题 {self.case_name} 自证失败：PRoPE KV Cache sink 槽位被覆写！"
                        f"max_diff=(k={pk_diff}, v={pv_diff})"
                    )
                prope_diff_str = f"k={pk_diff:.1f},v={pv_diff:.1f}"
                prope_sync_desc = (
                    "双套KV同频sink锁步(P_0^-1已静态烘焙于prope_kv_cache[0:1]，无需额外缓存viewmats/Ks)"
                )

            total_slots_frames = int(kv0["k"].shape[1]) // max(1, self.frame_seqlen)
            sink_indices = list(range(self.sink_frames))
            roll_range = f"[{self.sink_frames}:{total_slots_frames}]"
            evict_blocks_sorted = sorted(self.evicted_block_starts)
            print(
                f"[EXP01_ATTN_SINK] 考题={self.case_name} 自证通过 | "
                f"保留sink帧索引={sink_indices} (SINK_FRAMES={self.sink_frames}) | "
                f"滚动驱逐区间={roll_range} (总槽位={total_slots_frames}f/{int(kv0['k'].shape[1])}tok, 显存零额外增长) | "
                f"实际拦截并执行sink驱逐: kv_cache={self.kv_evict_calls}次, prope_kv_cache={self.prope_evict_calls}次 "
                f"(触发块 f_start={evict_blocks_sorted}) | "
                f"PRoPE同步={prope_sync_desc} | "
                f"首帧槽位逐比特校验 max_diff(kv=({kv_k_diff:.1f},{kv_v_diff:.1f}), prope=({prope_diff_str}))",
                flush=True,
            )


def build_variant_hooks(variant_name: str) -> dict[str, Any]:
    """run_eval.py --variant-plugin 标准入口。"""
    if variant_name not in SUPPORTED_VARIANTS:
        raise ValueError(
            f"[ERROR] exp01_attn_sink.py 仅支持变体 {sorted(SUPPORTED_VARIANTS)}，收到: {variant_name}"
        )
    controller = _AttnSinkController(variant_name=variant_name, sink_frames=SINK_FRAMES)
    return {
        "name": variant_name,
        "description": (
            f"Phase 6 exp01: Attention Sink (SINK_FRAMES={SINK_FRAMES}), "
            "永久保留第 0 帧主 KV 与 PRoPE KV 锚点，仅在 [1:20] 区间滚动驱逐，总槽位严格 20 帧零显存增长"
        ),
        "on_model_loaded": controller.on_model_loaded,
        "on_cache_init": controller.on_cache_init,
        "on_before_block": None,
        "on_after_block": controller.on_after_block,
    }
