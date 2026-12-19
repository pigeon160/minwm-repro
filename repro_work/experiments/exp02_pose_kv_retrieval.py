#!/usr/bin/env python3
"""Phase 6 受控实验 exp02_pose_kv_retrieval：Pose-Aware KV 关键帧召回 + 精确时间 RoPE 重映射。

核心机制（严格只读 ./minWM/ 与 repro_work/eval/，通过 run_eval.py --variant-plugin 零侵入接入）：
1. 相机位姿约定（minWM/minwm/processors/camera.py:L4-L6, L151-L156）：
   viewmats 为 OpenCV w2c（world-to-camera）外参 V = [R | t; 0 | 1]，因此：
   - 世界系相机中心 C = -R^T t，平移距离 d_trans = ||C_1 - C_2||_2；
   - 相对旋转测地角 d_rot = arccos(clip((tr(R_1 R_2^T) - 1) / 2, -1, 1))（角度制）。
2. CPU 侧 Pose Memory Bank（GPU 显存零增长）：
   - 当跨过 local_attn_size=20 即将触发驱逐前，将待淘汰的原始历史帧（按 src_frame_idx 去重）
     的 30 层 kv_cache["k"/"v"] 与 prope_kv_cache["k"/"v"] 以原 dtype（bf16）归档至 CPU；
   - 每次新考题 on_cache_init 彻底清空上一考题记忆库并 gc.collect()，防止多题连跑累积宿主内存。
3. 位姿相似度条件召回（默认 TOP_K=2）与无污染恢复：
   - 仅当当前块（f_end > local_attn_size）与 CPU 记忆库中存在满足
     d_trans <= MAX_TRANS_DIST 且 d_rot <= MAX_ROT_DEG 的历史帧时，才取出 Top-K 帧临时注入
     当前 20 帧窗口中最老的 K 个槽位（严格维持总槽位 20 不变）；远离起点时 0 触发；
   - 在 on_after_block 立即把被临时替换的原 K 个槽位恢复，保证后续块的滑动队列纯净无污染，
     且严禁召回帧被二次归档。
4. 1 步精确时间 RoPE 重映射（根治 exp01 Δt=21~35 外推变糊）：
   - 对齐 rope.py:L94-L108 正交通道切分（Wan2.1-1.3B head_dim=128 -> T:44, H:42, W:42），
     将召回 kv_cache["k"][..., :t_real_dim] 转为 complex128，乘以精确相位差
     freqs_T[t_dst] * conj(freqs_T[t_src]) 后转回原 dtype；后 84 维 H/W、kv_cache["v"] 与
     prope_kv_cache["k"/"v"] 原样不动。
"""

from __future__ import annotations

import gc
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

SUPPORTED_VARIANTS = {"exp02_pose_kv_retrieval"}

# 位姿匹配与召回超参（经 4 条锁定轨迹几何标定：long_drift 最小平移 1.36 >> 0.25 严格 0 命中）
TOP_K: int = 2
MAX_TRANS_DIST: float = 0.25
MAX_ROT_DEG: float = 10.0


def compute_pose_distance(viewmat_a: np.ndarray, viewmat_b: np.ndarray) -> tuple[float, float]:
    """计算两帧 OpenCV w2c 相机外参之间的世界系相机中心平移距离与旋转测地角（度）。"""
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
    """对单帧已烘焙 3D RoPE 的 Key 执行 1 步精确时间相位重映射（t_src -> t_dst）。

    仅旋转前 t_real_dim 维时间通道（Wan2.1-1.3B 为前 44 维），后 84 维 H/W 空间通道严格保持不动。
    """
    if t_src == t_dst:
        return k_frame.clone()

    head_dim = int(k_frame.shape[-1])
    t_complex_dim, t_real_dim = get_time_rope_dims(head_dim)
    freqs_t = freqs[:, :t_complex_dim]  # [max_len, t_complex_dim], complex128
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
    """从候选位姿库中检索与当前块最接近的 Top-K 历史帧，返回按 src_frame_idx 升序排列的列表。"""
    if top_k <= 0 or not bank_poses or not block_viewmats:
        return []

    scored: list[tuple[float, int, float, float]] = []
    for src_t, src_vm in bank_poses.items():
        best_score = float("inf")
        best_trans = float("inf")
        best_rot = float("inf")
        for cur_vm in block_viewmats:
            tr, rd = compute_pose_distance(cur_vm, src_vm)
            score = (tr / max(max_trans_dist, 1e-6)) + (rd / max(max_rot_deg, 1e-6))
            if score < best_score:
                best_score, best_trans, best_rot = score, tr, rd
        if best_trans <= max_trans_dist and best_rot <= max_rot_deg:
            # 平局时优先更早的原始历史帧（src_t 越小累积误差越低）
            scored.append((best_score, src_t, best_trans, best_rot))

    if not scored:
        return []

    scored.sort(key=lambda item: (round(item[0], 6), item[1]))
    chosen = scored[:top_k]
    chosen.sort(key=lambda item: item[1])  # 保持注入槽位内时间单调递增
    return [(src_t, tr, rd) for _, src_t, tr, rd in chosen]


class _PoseKVRetrievalController:
    """管理 exp02_pose_kv_retrieval 的 CPU 记忆库、条件召回、RoPE 重映射与无污染恢复。"""

    def __init__(
        self,
        variant_name: str,
        *,
        top_k: int = TOP_K,
        max_trans_dist: float = MAX_TRANS_DIST,
        max_rot_deg: float = MAX_ROT_DEG,
    ) -> None:
        self.variant_name = variant_name
        self.top_k = int(top_k)
        self.max_trans_dist = float(max_trans_dist)
        self.max_rot_deg = float(max_rot_deg)

        self.num_layers: int = 0
        self.num_frame_per_block: int = 4

        # 逐考题状态（每次 on_cache_init 彻底清空并回收）
        self.case_name: str = ""
        self.num_frames: int = 0
        self.frame_seqlen: int = 0
        self.local_attn_size: int = -1
        self.memory_bank: dict[int, _ArchivedFrame] = {}
        self.frame_viewmats: dict[int, np.ndarray] = {}

        # 逐块状态
        self._block_prepared: bool = False
        self._current_block_idx: int = -1
        self._current_f_start: int = 0
        self._current_f_end: int = 0
        self._pending_restore: dict[str, Any] | None = None

        # 运行期自证统计
        self.retrieval_hits: int = 0
        self.hit_records: list[str] = []
        self.archive_ms: float = 0.0
        self.retrieve_rope_ms: float = 0.0
        self.restore_ms: float = 0.0

    def _clear_case_memory(self) -> None:
        self.memory_bank.clear()
        self.frame_viewmats.clear()
        self._pending_restore = None
        self._block_prepared = False
        self._current_block_idx = -1
        self.retrieval_hits = 0
        self.hit_records = []
        self.archive_ms = 0.0
        self.retrieve_rope_ms = 0.0
        self.restore_ms = 0.0
        gc.collect()

    def on_model_loaded(self, model: nn.Module, env_info: dict[str, Any]) -> None:
        blocks = getattr(model, "blocks", None)
        if blocks is None or len(blocks) == 0:
            raise RuntimeError("[ERROR] 模型缺少 blocks 属性，无法挂载 exp02_pose_kv_retrieval！")

        self.num_layers = len(blocks)
        self.num_frame_per_block = int(getattr(model, "num_frame_per_block", 4))

        # 确保原生 sink_size=0（避免与 exp01 混杂，滑动窗口保持纯滚动以便精确追踪槽位）
        for blk in blocks:
            attn = getattr(blk, "self_attn", None)
            if attn is not None and hasattr(attn, "sink_size"):
                attn.sink_size = 0

        if not getattr(model, "_exp02_pose_kv_patched", False):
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
                    controller._prepare_block_on_first_step(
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
            model._exp02_pose_kv_patched = True

        print(
            f"[EXP02_POSE_KV_RETRIEVAL] 已零侵入挂载至 {self.num_layers} 层模型 | "
            f"TOP_K={self.top_k} | MAX_TRANS_DIST={self.max_trans_dist} | MAX_ROT_DEG={self.max_rot_deg} | "
            f"backend={env_info.get('active_attention_backend', 'unknown')}",
            flush=True,
        )

    def on_cache_init(
        self,
        cache: dict[str, Any],
        model: nn.Module,
        ctx: dict[str, Any],
    ) -> None:
        self._clear_case_memory()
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

    def on_before_block(
        self,
        block_idx: int,
        cache: dict[str, Any],
        meta: dict[str, Any],
        model: nn.Module,
    ) -> None:
        self._block_prepared = False
        self._current_block_idx = int(block_idx)
        self._current_f_start = int(meta["f_start"])
        self._current_f_end = int(meta["f_end"])
        self._pending_restore = None

    def _prepare_block_on_first_step(
        self,
        *,
        model: nn.Module,
        kv_cache: list[dict[str, torch.Tensor]],
        prope_kv_cache: list[dict[str, torch.Tensor]] | None,
        current_start: int,
        viewmats: torch.Tensor,
    ) -> None:
        # 1) 记录当前块每帧的 w2c 位姿（[B, n_f, 4, 4]）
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

        # 2) 检查当前块首步是否即将触发滑动窗口驱逐
        F = self.frame_seqlen
        num_new = n_f * F
        current_end = current_start + num_new
        kv_size = int(kv_cache[0]["k"].shape[1])
        global_end = int(kv_cache[0]["global_end_index"].item())
        local_end = int(kv_cache[0]["local_end_index"].item())
        will_evict = (current_end > global_end) and (num_new + local_end > kv_size)
        if not will_evict:
            return

        n_evict_tokens = num_new + local_end - kv_size
        n_evict_frames = n_evict_tokens // F
        if n_evict_frames <= 0:
            return

        # 3) 归档即将被左移淘汰的原始历史帧（槽位 [0 : n_evict_frames]）至 CPU Memory Bank
        t0 = time.perf_counter()
        oldest_global_frame = f_start - self.local_attn_size
        for slot_i in range(n_evict_frames):
            src_t = oldest_global_frame + slot_i
            if src_t < 0 or src_t in self.memory_bank:
                continue
            if src_t not in self.frame_viewmats:
                raise RuntimeError(f"[ERROR] 归档帧 src_t={src_t} 缺少对应 viewmat 记录！")
            s0, s1 = slot_i * F, (slot_i + 1) * F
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

        # 4) 在 CPU 记忆库中按刚体位姿距离检索 Top-K 相似帧
        #    驱逐后历史区为 [0 : local_attn_size - n_f]，待注入槽位为驱逐前的 [n_evict_frames : n_evict_frames + K]
        max_injectable = max(0, min(self.local_attn_size - n_evict_frames, self.local_attn_size - n_f))
        eff_top_k = min(self.top_k, max_injectable)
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

        # 5) 命中：备份即将落到最老 K 槽位的原帧（驱逐前位于 [n_evict_frames : n_evict_frames + K]），
        #    将召回帧搬回 GPU 并执行 1 步精确时间 RoPE 重映射后注入该区间。
        #    随后 blocks.py 首步左移会把它们准确送到 [0 : K]，供全部 4 步去噪与刷新共享。
        t1 = time.perf_counter()
        k_cnt = len(matches)
        device = kv_cache[0]["k"].device
        if model.freqs.device != device:
            model.freqs = model.freqs.to(device)

        b_s0 = n_evict_frames * F
        b_s1 = (n_evict_frames + k_cnt) * F
        backup_kv_k = [kv_cache[l]["k"][:, b_s0:b_s1].detach().to("cpu", copy=True) for l in range(self.num_layers)]
        backup_kv_v = [kv_cache[l]["v"][:, b_s0:b_s1].detach().to("cpu", copy=True) for l in range(self.num_layers)]
        if prope_kv_cache is not None:
            backup_pk = [prope_kv_cache[l]["k"][:, b_s0:b_s1].detach().to("cpu", copy=True) for l in range(self.num_layers)]
            backup_pv = [prope_kv_cache[l]["v"][:, b_s0:b_s1].detach().to("cpu", copy=True) for l in range(self.num_layers)]
        else:
            backup_pk, backup_pv = None, None

        hit_detail_parts: list[str] = []
        for j, (src_t, trans_dist, rot_deg) in enumerate(matches):
            dst_t = oldest_global_frame + n_evict_frames + j
            archived = self.memory_bank[src_t]
            slot_s0 = (n_evict_frames + j) * F
            slot_s1 = (n_evict_frames + j + 1) * F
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
        # 若本块触发了临时注入，在块完成后立即恢复 [0 : K] 原槽位，防止滑动队列被污染
        if self._pending_restore is not None:
            t2 = time.perf_counter()
            rest = self._pending_restore
            k_cnt = int(rest["k_cnt"])
            end_tok = k_cnt * self.frame_seqlen
            kv_cache = cache["kv_cache"]
            prope_kv_cache = cache.get("prope_kv_cache")
            device = kv_cache[0]["k"].device
            for l in range(self.num_layers):
                kv_cache[l]["k"][:, :end_tok].copy_(rest["kv_k"][l].to(device=device, non_blocking=False))
                kv_cache[l]["v"][:, :end_tok].copy_(rest["kv_v"][l].to(device=device, non_blocking=False))
                if prope_kv_cache is not None and rest["prope_k"] is not None and rest["prope_v"] is not None:
                    prope_kv_cache[l]["k"][:, :end_tok].copy_(rest["prope_k"][l].to(device=device, non_blocking=False))
                    prope_kv_cache[l]["v"][:, :end_tok].copy_(rest["prope_v"][l].to(device=device, non_blocking=False))
            self._pending_restore = None
            self.restore_ms += (time.perf_counter() - t2) * 1000.0

        # 考题末块完成后打印完整运行期自证摘要，并校验总槽位零增长
        f_end = int(meta.get("f_end", 0))
        if self.num_frames > 0 and f_end >= self.num_frames:
            kv0 = cache["kv_cache"][0]
            total_slots_frames = int(kv0["k"].shape[1]) // max(1, self.frame_seqlen)
            expected_archived = (
                max(0, self.num_frames - self.local_attn_size) if self.local_attn_size != -1 else 0
            )
            if len(self.memory_bank) != expected_archived:
                raise RuntimeError(
                    f"[ERROR] 考题 {self.case_name} 自证失败：预期归档 {expected_archived} 帧，"
                    f"实际归档 {len(self.memory_bank)} 帧！"
                )
            total_overhead_ms = self.archive_ms + self.retrieve_rope_ms + self.restore_ms
            hits_str = "; ".join(self.hit_records) if self.hit_records else "NONE(0 hits)"
            print(
                f"[EXP02_POSE_KV_RETRIEVAL] 考题={self.case_name} 自证通过 | "
                f"archived_frames={len(self.memory_bank)} | retrieval_hits={self.retrieval_hits} | "
                f"total_slots={total_slots_frames}f/{int(kv0['k'].shape[1])}tok (显存零额外增长) | "
                f"overhead={total_overhead_ms:.1f}ms (archive={self.archive_ms:.1f}ms, "
                f"retrieve+rope={self.retrieve_rope_ms:.1f}ms, restore={self.restore_ms:.1f}ms) | "
                f"hits={hits_str}",
                flush=True,
            )


def build_variant_hooks(variant_name: str) -> dict[str, Any]:
    """run_eval.py --variant-plugin 标准入口。"""
    if variant_name not in SUPPORTED_VARIANTS:
        raise ValueError(
            f"[ERROR] exp02_pose_kv_retrieval.py 仅支持变体 {sorted(SUPPORTED_VARIANTS)}，收到: {variant_name}"
        )
    controller = _PoseKVRetrievalController(
        variant_name=variant_name,
        top_k=TOP_K,
        max_trans_dist=MAX_TRANS_DIST,
        max_rot_deg=MAX_ROT_DEG,
    )
    return {
        "name": variant_name,
        "description": (
            f"Phase 6 exp02: Pose-Aware KV Retrieval (TOP_K={TOP_K}, "
            f"d_trans<={MAX_TRANS_DIST}, d_rot<={MAX_ROT_DEG}°) + 1步精确时间RoPE重映射 + 无污染槽位恢复"
        ),
        "on_model_loaded": controller.on_model_loaded,
        "on_cache_init": controller.on_cache_init,
        "on_before_block": controller.on_before_block,
        "on_after_block": controller.on_after_block,
    }
