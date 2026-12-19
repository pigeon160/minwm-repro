#!/usr/bin/env python3
"""Phase 6 合体实验 exp03_sink_pose_hybrid：RoPE 重映射 Attention Sink (exp01b) + Pose-Aware KV 召回 (exp02)。

核心架构（零侵入 --variant-plugin，严格只读 ./minWM/ 与 repro_work/eval/）：
1. 槽位 0（继承 exp01b）：
   - 开启原生 CausalWanSelfAttention.sink_size = 1 双套缓存锁步保留，总槽位严格维持 20 帧；
   - BLK00 clean refresh 后在 GPU 保存 30 层第 0 帧原始 kv_cache["k"]（t_src=0）只读快照（~137 MiB，
     每次新考题 on_cache_init 自动清空）；
   - 跨窗块（f_start > history_span，实跑 BLK05..BLK08）在 on_before_block 从原始快照一次性将前 44 维
     时间通道重映射到 t_dst = f_start - history_span（实跑 4/8/12/16），后 84 维 H/W、kv_cache["v"] 与
     prope_kv_cache["k"/"v"] 保持逐比特不动。
2. 槽位 1..2（继承 exp02 并严格避让槽位 0）：
   - 去重归档：每次跨窗驱逐前，blocks.py（sink_size=1）即将淘汰的是滚动区槽位 [1 : 1+n_evict]
     （对应原始全局帧号 oldest_rolling = f_start - local_attn_size + 1 >= 1）；仅归档 src_t >= 1 的
     原始历史帧至 CPU Pose Memory Bank（严禁归档 src_t == 0 或召回帧；新考题 on_cache_init 彻底清空）；
   - 位姿匹配与注入：使用 OpenCV w2c 刚体距离（TOP_K=2, d_trans <= 0.25, d_rot <= 10.0°）从 CPU 池
     检索最相似的 src_t >= 1 历史帧，用 1 步相位差将前 44 维时间 RoPE 重映射到紧邻槽位 0 之后的
     t_dst = f_start - history_span + 1 + j（实跑 f_start-15, f_start-14），驱逐前注入槽位
     [1+n_evict : 1+n_evict+K]（即 [5 : 5+K]），经 blocks.py 首步左移精准落入槽位 [1 : 1+K]，
     确保整个 16 帧历史窗口时间索引严格单调递增、零碰撞、Δt ∈ [14, 19]；
   - 无污染恢复：在 on_after_block 精准恢复槽位 [1 : 1+K] 原滚动帧，绝对不改动槽位 0。
"""

from __future__ import annotations

import gc
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

SINK_FRAMES: int = 1
TOP_K: int = 2
MAX_TRANS_DIST: float = 0.25
MAX_ROT_DEG: float = 10.0
SUPPORTED_VARIANTS = {"exp03_sink_pose_hybrid"}


def compute_pose_distance(viewmat_a: np.ndarray, viewmat_b: np.ndarray) -> tuple[float, float]:
    """计算两帧 OpenCV w2c 外参之间的世界系相机中心平移 L2 距离与旋转测地角（度）。"""
    va = np.asarray(viewmat_a, dtype=np.float64)
    vb = np.asarray(viewmat_b, dtype=np.float64)
    r_a, t_a = va[:3, :3], va[:3, 3]
    r_b, t_b = vb[:3, :3], vb[:3, 3]
    center_a = -(r_a.T @ t_a)
    center_b = -(r_b.T @ t_b)
    trans_dist = float(np.linalg.norm(center_a - center_b))

    r_rel = r_a @ r_b.T
    cos_angle = float(np.clip((np.trace(r_rel) - 1.0) * 0.5, -1.0, 1.0))
    rot_deg = float(math.degrees(math.acos(cos_angle)))
    return trans_dist, rot_deg


def get_time_rope_dims(head_dim: int) -> tuple[int, int]:
    """返回对齐 rope.py:L94-L95 的时间维复数通道数与实数通道数（head_dim=128 -> 22, 44）。"""
    c = head_dim // 2
    t_complex_dim = c - 2 * (c // 3)
    return t_complex_dim, t_complex_dim * 2


def remap_key_time_rope(
    k_frame: torch.Tensor,
    freqs: torch.Tensor,
    t_src: int,
    t_dst: int,
) -> torch.Tensor:
    """对单帧已烘焙 3D RoPE 的 Key 执行 1 步精确时间相位重映射（t_src -> t_dst）。"""
    if t_src == t_dst:
        return k_frame.clone()

    head_dim = int(k_frame.shape[-1])
    t_complex_dim, t_real_dim = get_time_rope_dims(head_dim)
    freqs_t = freqs[:, :t_complex_dim]
    if t_src < 0 or t_dst < 0 or t_src >= freqs_t.shape[0] or t_dst >= freqs_t.shape[0]:
        raise ValueError(f"[ERROR] RoPE 时间索引越界: t_src={t_src}, t_dst={t_dst}, max={freqs_t.shape[0]}")

    delta_phase = (freqs_t[t_dst] * torch.conj(freqs_t[t_src])).to(device=k_frame.device)
    k_out = k_frame.clone()
    k_t_real = k_out[..., :t_real_dim].to(torch.float64).reshape(*k_out.shape[:-1], t_complex_dim, 2)
    k_t_complex = torch.view_as_complex(k_t_real)
    k_t_remapped = torch.view_as_real(
        k_t_complex * delta_phase.view(*([1] * (k_t_complex.ndim - 1)), t_complex_dim)
    ).flatten(-2)
    k_out[..., :t_real_dim] = k_t_remapped.to(dtype=k_out.dtype)
    return k_out


class _ArchivedFrame:
    __slots__ = ("src_frame_idx", "viewmat_np", "kv_k", "kv_v", "prope_k", "prope_v")

    def __init__(
        self,
        *,
        src_frame_idx: int,
        viewmat_np: np.ndarray,
        kv_k: list[torch.Tensor],
        kv_v: list[torch.Tensor],
        prope_k: list[torch.Tensor] | None,
        prope_v: list[torch.Tensor] | None,
    ) -> None:
        self.src_frame_idx = src_frame_idx
        self.viewmat_np = viewmat_np
        self.kv_k = kv_k
        self.kv_v = kv_v
        self.prope_k = prope_k
        self.prope_v = prope_v


def select_topk_pose_matches(
    block_viewmats: list[np.ndarray],
    bank_poses: dict[int, np.ndarray],
    *,
    top_k: int = TOP_K,
    max_trans_dist: float = MAX_TRANS_DIST,
    max_rot_deg: float = MAX_ROT_DEG,
) -> list[tuple[int, float, float]]:
    """从 src_t >= 1 的候选位姿库中检索与当前块最接近的 Top-K 历史帧（按 src_t 升序返回）。"""
    if top_k <= 0 or not bank_poses or not block_viewmats:
        return []

    scored: list[tuple[float, int, float, float]] = []
    for src_t, src_vm in bank_poses.items():
        if src_t < 1:
            continue
        best_score = float("inf")
        best_trans = float("inf")
        best_rot = float("inf")
        for cur_vm in block_viewmats:
            tr, rd = compute_pose_distance(cur_vm, src_vm)
            score = (tr / max(max_trans_dist, 1e-6)) + (rd / max(max_rot_deg, 1e-6))
            if score < best_score:
                best_score, best_trans, best_rot = score, tr, rd
        if best_trans <= max_trans_dist and best_rot <= max_rot_deg:
            scored.append((best_score, src_t, best_trans, best_rot))

    if not scored:
        return []

    scored.sort(key=lambda item: (round(item[0], 6), item[1]))
    chosen = scored[:top_k]
    chosen.sort(key=lambda item: item[1])
    return [(src_t, tr, rd) for _, src_t, tr, rd in chosen]


class _SinkPoseHybridController:
    """管理 exp03_sink_pose_hybrid 的槽位 0 RoPE 重映射 Sink 与槽位 1..2 条件召回/无污染恢复。"""

    def __init__(
        self,
        variant_name: str,
        *,
        sink_frames: int = SINK_FRAMES,
        top_k: int = TOP_K,
        max_trans_dist: float = MAX_TRANS_DIST,
        max_rot_deg: float = MAX_ROT_DEG,
    ) -> None:
        self.variant_name = variant_name
        self.sink_frames = int(sink_frames)
        self.top_k = int(top_k)
        self.max_trans_dist = float(max_trans_dist)
        self.max_rot_deg = float(max_rot_deg)

        self.num_layers: int = 0
        self.num_frame_per_block: int = 4

        # 逐考题状态（每次 on_cache_init 彻底清空释放）
        self.case_name: str = ""
        self.num_frames: int = 0
        self.frame_seqlen: int = 0
        self.local_attn_size: int = -1

        # 槽位 0（exp01b）状态
        self.orig_sink_kv_k_gpu: list[torch.Tensor] | None = None
        self.audit_l0_kv_k_hw: torch.Tensor | None = None
        self.audit_l0_kv_v: torch.Tensor | None = None
        self.audit_l0_prope_kv: tuple[torch.Tensor, torch.Tensor] | None = None
        self.sink_remap_trace: list[str] = []
        self.sink_remap_ms: float = 0.0

        # 槽位 1..2（exp02）状态
        self.memory_bank: dict[int, _ArchivedFrame] = {}
        self.frame_viewmats: dict[int, np.ndarray] = {}
        self._block_prepared: bool = False
        self._current_block_idx: int = -1
        self._pending_restore: dict[str, Any] | None = None
        self.retrieval_hits: int = 0
        self.hit_records: list[str] = []
        self.archive_ms: float = 0.0
        self.retrieve_rope_ms: float = 0.0
        self.restore_ms: float = 0.0
        self.max_restore_diff: float = 0.0

    def _reset_case_state(self) -> None:
        self.orig_sink_kv_k_gpu = None
        self.audit_l0_kv_k_hw = None
        self.audit_l0_kv_v = None
        self.audit_l0_prope_kv = None
        self.sink_remap_trace = []
        self.sink_remap_ms = 0.0

        self.memory_bank.clear()
        self.frame_viewmats.clear()
        self._block_prepared = False
        self._current_block_idx = -1
        self._pending_restore = None
        self.retrieval_hits = 0
        self.hit_records = []
        self.archive_ms = 0.0
        self.retrieve_rope_ms = 0.0
        self.restore_ms = 0.0
        self.max_restore_diff = 0.0

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def on_model_loaded(self, model: nn.Module, env_info: dict[str, Any]) -> None:
        blocks = getattr(model, "blocks", None)
        if blocks is None or len(blocks) == 0:
            raise RuntimeError("[ERROR] 模型缺少 blocks 属性，无法挂载 exp03_sink_pose_hybrid！")

        self.num_layers = len(blocks)
        self.num_frame_per_block = int(getattr(model, "num_frame_per_block", 4))
        model_local_attn = int(getattr(model, "local_attn_size", -1))
        if model_local_attn != -1 and model_local_attn <= self.sink_frames + self.num_frame_per_block:
            raise ValueError(
                f"[ERROR] local_attn_size={model_local_attn} 过小，不足以容纳 "
                f"sink_frames={self.sink_frames} + num_frame_per_block={self.num_frame_per_block}"
            )

        # 开启原生 sink_size=1 双缓存锁步保留
        for layer_idx, blk in enumerate(blocks):
            attn = getattr(blk, "self_attn", None)
            if attn is None or not hasattr(attn, "sink_size"):
                raise RuntimeError(f"[ERROR] 第 {layer_idx} 层缺少 CausalWanSelfAttention.sink_size！")
            attn.sink_size = self.sink_frames

        if not getattr(model, "_exp03_sink_pose_hybrid_patched", False):
            orig_forward_inf = model._forward_inference
            controller = self

            def _wrapped_forward_inference(
                x,
                t,
                context,
                seq_len,
                clip_fea=None,
                y=None,
                kv_cache=None,
                crossattn_cache=None,
                current_start=0,
                cache_start=0,
                viewmats=None,
                Ks=None,
                prope_kv_cache=None,
            ):
                if (
                    not controller._block_prepared
                    and kv_cache is not None
                    and viewmats is not None
                ):
                    controller._prepare_pose_retrieval_on_first_step(
                        model=model,
                        kv_cache=kv_cache,
                        prope_kv_cache=prope_kv_cache,
                        current_start=int(current_start),
                        viewmats=viewmats,
                    )
                    controller._block_prepared = True

                return orig_forward_inf(
                    x,
                    t,
                    context,
                    seq_len,
                    clip_fea=clip_fea,
                    y=y,
                    kv_cache=kv_cache,
                    crossattn_cache=crossattn_cache,
                    current_start=current_start,
                    cache_start=cache_start,
                    viewmats=viewmats,
                    Ks=Ks,
                    prope_kv_cache=prope_kv_cache,
                )

            model._forward_inference = _wrapped_forward_inference
            model._exp03_sink_pose_hybrid_patched = True

        print(
            f"[EXP03_SINK_POSE_HYBRID] 已零侵入挂载至 {self.num_layers} 层模型 | "
            f"slot0=sink_size:{self.sink_frames}+RoPE重映射 | "
            f"slot1..2=TOP_K:{self.top_k}(d<={self.max_trans_dist}, r<={self.max_rot_deg}°, src_t>=1) | "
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
        self._block_prepared = False
        self._current_block_idx = int(block_idx)
        self._pending_restore = None

        if self.local_attn_size == -1:
            return

        f_start = int(meta["f_start"])
        f_end = int(meta["f_end"])
        history_span = self.local_attn_size - self.num_frame_per_block  # 实跑=16，dry-run=4
        if f_end <= self.local_attn_size or f_start <= history_span:
            return

        # 槽位 0：从 BLK00 原始 t_src=0 GPU 快照一次性重映射至 t_dst = f_start - history_span
        if self.orig_sink_kv_k_gpu is None:
            raise RuntimeError(f"[ERROR] 考题 {self.case_name} BLK{block_idx:02d} 缺少 BLK00 原始 t_src=0 快照！")

        t_dst_sink = f_start - history_span  # 实跑: BLK05->4, BLK06->8, BLK07->12, BLK08->16
        sink_tokens = self.sink_frames * self.frame_seqlen
        kv_cache = cache["kv_cache"]
        device = kv_cache[0]["k"].device
        if model.freqs.device != device:
            model.freqs = model.freqs.to(device)

        t0 = time.perf_counter()
        for l in range(self.num_layers):
            k_remapped = remap_key_time_rope(
                self.orig_sink_kv_k_gpu[l], model.freqs, t_src=0, t_dst=t_dst_sink
            )
            kv_cache[l]["k"][:, :sink_tokens].copy_(k_remapped)
        self.sink_remap_ms += (time.perf_counter() - t0) * 1000.0
        self.sink_remap_trace.append(f"BLK{block_idx:02d}(f{f_start}..{f_end-1}):0->{t_dst_sink}")

    def _prepare_pose_retrieval_on_first_step(
        self,
        *,
        model: nn.Module,
        kv_cache: list[dict[str, torch.Tensor]],
        prope_kv_cache: list[dict[str, torch.Tensor]] | None,
        current_start: int,
        viewmats: torch.Tensor,
    ) -> None:
        # 1) 记录当前块每帧的 w2c 位姿
        n_f = int(viewmats.shape[1])
        f_start = current_start // max(1, self.frame_seqlen)
        f_end = f_start + n_f
        block_vms: list[np.ndarray] = []
        for i in range(n_f):
            vm_np = viewmats[0, i].detach().float().cpu().numpy().copy()
            self.frame_viewmats[f_start + i] = vm_np
            block_vms.append(vm_np)

        if self.local_attn_size == -1:
            return

        # 2) 检查当前块首步是否即将触发滑动驱逐
        F = self.frame_seqlen
        num_new = n_f * F
        current_end = current_start + num_new
        kv_size = int(kv_cache[0]["k"].shape[1])
        global_end = int(kv_cache[0]["global_end_index"].item())
        local_end = int(kv_cache[0]["local_end_index"].item())
        will_evict = (current_end > global_end) and (num_new + local_end > kv_size)
        if not will_evict:
            return

        n_evict_frames = (num_new + local_end - kv_size) // F
        if n_evict_frames <= 0:
            return

        # 3) 归档即将被 blocks.py（sink_size=1）淘汰的滚动区槽位 [1 : 1 + n_evict_frames]
        #    其对应全局帧号为 oldest_rolling = f_start - local_attn_size + 1 >= 1（绝不含 0）
        t0 = time.perf_counter()
        oldest_rolling = f_start - self.local_attn_size + self.sink_frames
        for offset in range(n_evict_frames):
            src_t = oldest_rolling + offset
            if src_t < 1:
                raise RuntimeError(f"[ERROR] 归档逻辑越界：严禁归档 src_t={src_t} (< 1)！")
            if src_t in self.memory_bank:
                continue
            if src_t not in self.frame_viewmats:
                raise RuntimeError(f"[ERROR] 归档帧 src_t={src_t} 缺少对应 viewmat 记录！")
            slot_idx = self.sink_frames + offset
            s0, s1 = slot_idx * F, (slot_idx + 1) * F
            kv_k_layers = [kv_cache[l]["k"][:, s0:s1].detach().to("cpu", copy=True) for l in range(self.num_layers)]
            kv_v_layers = [kv_cache[l]["v"][:, s0:s1].detach().to("cpu", copy=True) for l in range(self.num_layers)]
            if prope_kv_cache is not None:
                pk_layers = [prope_kv_cache[l]["k"][:, s0:s1].detach().to("cpu", copy=True) for l in range(self.num_layers)]
                pv_layers = [prope_kv_cache[l]["v"][:, s0:s1].detach().to("cpu", copy=True) for l in range(self.num_layers)]
            else:
                pk_layers, pv_layers = None, None
            self.memory_bank[src_t] = _ArchivedFrame(
                src_frame_idx=src_t,
                viewmat_np=self.frame_viewmats[src_t],
                kv_k=kv_k_layers,
                kv_v=kv_v_layers,
                prope_k=pk_layers,
                prope_v=pv_layers,
            )
        self.archive_ms += (time.perf_counter() - t0) * 1000.0

        # 4) 在 src_t >= 1 的 CPU 记忆库中检索 Top-K 相似位姿帧
        #    blocks.py(sink=1) 左移后，滚动历史区为 [1 : local_attn_size - n_f]（长度 n_roll = W - n_evict - 1）
        n_roll_frames = max(0, self.local_attn_size - n_evict_frames - self.sink_frames)
        eff_top_k = min(self.top_k, n_roll_frames)
        bank_poses = {k: v.viewmat_np for k, v in self.memory_bank.items()}
        matches = select_topk_pose_matches(
            block_vms,
            bank_poses,
            top_k=eff_top_k,
            max_trans_dist=self.max_trans_dist,
            max_rot_deg=self.max_rot_deg,
        )
        if not matches:
            return

        # 5) 命中：驱逐前位于 [1 + n_evict : 1 + n_evict + K] 的原滚动帧在 Step 1 左移后会落到 [1 : 1 + K]。
        #    备份这些原帧至 CPU，将召回帧搬回 GPU 并重映射到 t_dst = f_start - history_span + 1 + j
        #    （实跑 f_start-15, f_start-14），注入 [1 + n_evict : 1 + n_evict + K]（严格避让槽位 0）。
        t1 = time.perf_counter()
        k_cnt = len(matches)
        history_span = self.local_attn_size - self.num_frame_per_block
        inject_slot_start = self.sink_frames + n_evict_frames  # 1 + 4 = 5
        b_s0 = inject_slot_start * F
        b_s1 = (inject_slot_start + k_cnt) * F
        device = kv_cache[0]["k"].device
        if model.freqs.device != device:
            model.freqs = model.freqs.to(device)

        backup_kv_k = [kv_cache[l]["k"][:, b_s0:b_s1].detach().to("cpu", copy=True) for l in range(self.num_layers)]
        backup_kv_v = [kv_cache[l]["v"][:, b_s0:b_s1].detach().to("cpu", copy=True) for l in range(self.num_layers)]
        if prope_kv_cache is not None:
            backup_pk = [prope_kv_cache[l]["k"][:, b_s0:b_s1].detach().to("cpu", copy=True) for l in range(self.num_layers)]
            backup_pv = [prope_kv_cache[l]["v"][:, b_s0:b_s1].detach().to("cpu", copy=True) for l in range(self.num_layers)]
        else:
            backup_pk, backup_pv = None, None

        hit_detail_parts: list[str] = []
        for j, (src_t, trans_dist, rot_deg) in enumerate(matches):
            dst_t = f_start - history_span + 1 + j  # 紧邻槽位 0 (f_start - history_span) 之后
            archived = self.memory_bank[src_t]
            slot_s0 = (inject_slot_start + j) * F
            slot_s1 = (inject_slot_start + j + 1) * F
            for l in range(self.num_layers):
                k_gpu = archived.kv_k[l].to(device=device, non_blocking=False)
                v_gpu = archived.kv_v[l].to(device=device, non_blocking=False)
                k_remapped = remap_key_time_rope(k_gpu, model.freqs, t_src=src_t, t_dst=dst_t)
                kv_cache[l]["k"][:, slot_s0:slot_s1].copy_(k_remapped)
                kv_cache[l]["v"][:, slot_s0:slot_s1].copy_(v_gpu)
                if prope_kv_cache is not None and archived.prope_k is not None and archived.prope_v is not None:
                    pk_gpu = archived.prope_k[l].to(device=device, non_blocking=False)
                    pv_gpu = archived.prope_v[l].to(device=device, non_blocking=False)
                    prope_kv_cache[l]["k"][:, slot_s0:slot_s1].copy_(pk_gpu)
                    prope_kv_cache[l]["v"][:, slot_s0:slot_s1].copy_(pv_gpu)
            hit_detail_parts.append(f"({src_t}->{dst_t}, d={trans_dist:.3f}, r={rot_deg:.1f}°)")

        self._pending_restore = {
            "k_cnt": k_cnt,
            "kv_k": backup_kv_k,
            "kv_v": backup_kv_v,
            "prope_k": backup_pk,
            "prope_v": backup_pv,
        }
        self.retrieval_hits += 1
        self.hit_records.append(f"BLK{self._current_block_idx:02d}(f{f_start}..{f_end-1})->[{', '.join(hit_detail_parts)}]")
        self.retrieve_rope_ms += (time.perf_counter() - t1) * 1000.0

    def on_after_block(
        self,
        block_idx: int,
        clean: torch.Tensor,
        cache: dict[str, Any],
        meta: dict[str, Any],
        model: nn.Module,
    ) -> None:
        F = self.frame_seqlen
        sink_tokens = self.sink_frames * F
        kv_cache = cache["kv_cache"]
        prope_cache = cache.get("prope_kv_cache")

        # BLK00 完成后，保存 30 层第 0 帧原始 kv_cache["k"]（t_src=0）只读 GPU 快照
        if block_idx == 0:
            self.orig_sink_kv_k_gpu = [
                kv_cache[l]["k"][:, :sink_tokens].detach().clone() for l in range(self.num_layers)
            ]
            _, t_real_dim = get_time_rope_dims(int(kv_cache[0]["k"].shape[-1]))
            self.audit_l0_kv_k_hw = kv_cache[0]["k"][:, :sink_tokens, :, t_real_dim:].detach().clone().cpu()
            self.audit_l0_kv_v = kv_cache[0]["v"][:, :sink_tokens].detach().clone().cpu()
            if prope_cache is not None:
                self.audit_l0_prope_kv = (
                    prope_cache[0]["k"][:, :sink_tokens].detach().clone().cpu(),
                    prope_cache[0]["v"][:, :sink_tokens].detach().clone().cpu(),
                )

        # 若本块触发了槽位 1..2 临时注入，精准恢复 [1 : 1+K]，绝对不触碰槽位 0
        if self._pending_restore is not None:
            t2 = time.perf_counter()
            rest = self._pending_restore
            k_cnt = int(rest["k_cnt"])
            r_s0 = self.sink_frames * F
            r_s1 = (self.sink_frames + k_cnt) * F
            device = kv_cache[0]["k"].device
            for l in range(self.num_layers):
                kv_cache[l]["k"][:, r_s0:r_s1].copy_(rest["kv_k"][l].to(device=device, non_blocking=False))
                kv_cache[l]["v"][:, r_s0:r_s1].copy_(rest["kv_v"][l].to(device=device, non_blocking=False))
                if prope_cache is not None and rest["prope_k"] is not None and rest["prope_v"] is not None:
                    prope_cache[l]["k"][:, r_s0:r_s1].copy_(rest["prope_k"][l].to(device=device, non_blocking=False))
                    prope_cache[l]["v"][:, r_s0:r_s1].copy_(rest["prope_v"][l].to(device=device, non_blocking=False))

            # 校验层 0 槽位 [1 : 1+K] 恢复误差严格为 0.0
            d_k = float((kv_cache[0]["k"][:, r_s0:r_s1].detach().cpu() - rest["kv_k"][0]).abs().max().item())
            d_v = float((kv_cache[0]["v"][:, r_s0:r_s1].detach().cpu() - rest["kv_v"][0]).abs().max().item())
            cur_diff = max(d_k, d_v)
            if prope_cache is not None and rest["prope_k"] is not None and rest["prope_v"] is not None:
                d_pk = float((prope_cache[0]["k"][:, r_s0:r_s1].detach().cpu() - rest["prope_k"][0]).abs().max().item())
                d_pv = float((prope_cache[0]["v"][:, r_s0:r_s1].detach().cpu() - rest["prope_v"][0]).abs().max().item())
                cur_diff = max(cur_diff, d_pk, d_pv)
            self.max_restore_diff = max(self.max_restore_diff, cur_diff)
            if cur_diff > 0.0:
                raise RuntimeError(f"[ERROR] 考题 {self.case_name} BLK{block_idx:02d} 槽位 1..2 恢复误差非零: {cur_diff}")
            self._pending_restore = None
            self.restore_ms += (time.perf_counter() - t2) * 1000.0

        # 考题末块完成后执行完整自证校验并打印摘要
        f_end = int(meta.get("f_end", 0))
        if self.num_frames > 0 and f_end >= self.num_frames:
            expected_archived = (
                max(0, self.num_frames - self.local_attn_size) if self.local_attn_size != -1 else 0
            )
            if len(self.memory_bank) != expected_archived:
                raise RuntimeError(
                    f"[ERROR] 考题 {self.case_name} 自证失败：预期归档 {expected_archived} 帧，"
                    f"实际归档 {len(self.memory_bank)} 帧！"
                )
            if 0 in self.memory_bank:
                raise RuntimeError(f"[ERROR] 考题 {self.case_name} 自证失败：CPU 归档池错误包含 src_t=0！")
            min_src_t = min(self.memory_bank.keys()) if self.memory_bank else None
            if min_src_t is not None and min_src_t < 1:
                raise RuntimeError(f"[ERROR] 考题 {self.case_name} 自证失败：min_src_t={min_src_t} < 1！")

            # 槽位 0 逐比特零漂移校验（H/W 84 维、kv_v、prope_k/v）
            _, t_real_dim = get_time_rope_dims(int(kv_cache[0]["k"].shape[-1]))
            hw_diff = float(
                (kv_cache[0]["k"][:, :sink_tokens, :, t_real_dim:].detach().cpu() - self.audit_l0_kv_k_hw)
                .abs()
                .max()
                .item()
            )
            kv_v_diff = float(
                (kv_cache[0]["v"][:, :sink_tokens].detach().cpu() - self.audit_l0_kv_v).abs().max().item()
            )
            if hw_diff > 0.0 or kv_v_diff > 0.0:
                raise RuntimeError(
                    f"[ERROR] 考题 {self.case_name} 槽位 0 异常：hw_diff={hw_diff}, kv_v_diff={kv_v_diff}"
                )

            prope_str = "disabled"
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
                        f"[ERROR] 考题 {self.case_name} prope_kv_cache 槽位 0 异常：pk={pk_diff}, pv={pv_diff}"
                    )
                prope_str = f"PASS(max_diff=({pk_diff:.1f},{pv_diff:.1f}))"

            total_slots_frames = int(kv_cache[0]["k"].shape[1]) // max(1, F)
            hits_str = "; ".join(self.hit_records) if self.hit_records else "NONE(0 hits)"
            total_ms = self.sink_remap_ms + self.archive_ms + self.retrieve_rope_ms + self.restore_ms
            print(
                f"[EXP03_SINK_POSE_HYBRID] 考题={self.case_name} 自证通过 | "
                f"sink_remap_trace=[{', '.join(self.sink_remap_trace)}] | "
                f"archived_frames={len(self.memory_bank)} (min_src_t={min_src_t}, 0_excluded=True) | "
                f"retrieval_hits={self.retrieval_hits} | hits={hits_str} | "
                f"total_slots={total_slots_frames}f | "
                f"slot0_audit(hw_diff={hw_diff:.1f}, kv_v_diff={kv_v_diff:.1f}, prope={prope_str}) | "
                f"slot1_2_restore_max_diff={self.max_restore_diff:.1f} | "
                f"overhead={total_ms:.1f}ms (sink={self.sink_remap_ms:.1f}ms, arch={self.archive_ms:.1f}ms, "
                f"ret={self.retrieve_rope_ms:.1f}ms, rest={self.restore_ms:.1f}ms)",
                flush=True,
            )

            # 释放 30 层只读 GPU 快照
            self.orig_sink_kv_k_gpu = None


def build_variant_hooks(variant_name: str) -> dict[str, Any]:
    """run_eval.py --variant-plugin 标准入口。"""
    if variant_name not in SUPPORTED_VARIANTS:
        raise ValueError(
            f"[ERROR] exp03_sink_pose_hybrid.py 仅支持变体 {sorted(SUPPORTED_VARIANTS)}，收到: {variant_name}"
        )
    controller = _SinkPoseHybridController(
        variant_name=variant_name,
        sink_frames=SINK_FRAMES,
        top_k=TOP_K,
        max_trans_dist=MAX_TRANS_DIST,
        max_rot_deg=MAX_ROT_DEG,
    )
    return {
        "name": variant_name,
        "description": (
            f"Phase 6 exp03: Hybrid RoPE-Remapped Sink (slot0: t=0->f_start-16) + "
            f"Pose-Aware KV Retrieval (slot1..2: TOP_K={TOP_K}, src_t>=1 -> f_start-15/14, 无污染恢复)"
        ),
        "on_model_loaded": controller.on_model_loaded,
        "on_cache_init": controller.on_cache_init,
        "on_before_block": controller.on_before_block,
        "on_after_block": controller.on_after_block,
    }
