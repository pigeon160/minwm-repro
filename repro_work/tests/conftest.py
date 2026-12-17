"""Phase 2 纯 CPU 缩微不变量测试公共配置与辅助工厂。

硬红线约束:
1. 严格不修改 ./minWM/，仅通过 sys.path 只读导入真实模块。
2. 严禁替换注意力算子或 Mock 核心模块：仅对 attention() 提供薄参数透传封装，
   当输入为 fp32 且调用方未显式传入 dtype 时，透传 dtype=torch.float32 给原始 attention()。
3. 严禁放宽断言阈值。
"""

from __future__ import annotations

import functools
import inspect
import math
import sys
import sysconfig
from pathlib import Path

import pytest
import torch

# 纯 CPU 环境若缺少 Python.h（未安装 python3-dev），torch.compile 的 Inductor C++ 后端会因
# 无法 #include <Python.h> 而失败。此时通过 PyTorch 官方 compiler stance 切为 force_eager，
# 仍执行完全相同的真实 flex_attention / create_block_mask 数学实现（零 Mock、不改 minWM）。
_PY_INCLUDE = Path(sysconfig.get_paths().get("include", "")) / "Python.h"
if not torch.cuda.is_available() and not _PY_INCLUDE.exists():
    torch.compiler.set_stance("force_eager")

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
MINWM_ROOT = WORKSPACE_ROOT / "minWM"
if str(MINWM_ROOT) not in sys.path:
    sys.path.insert(0, str(MINWM_ROOT))


@pytest.fixture(autouse=True)
def fp32_attention_passthrough(monkeypatch: pytest.MonkeyPatch):
    """薄参数透传封装：避免 fp32 CPU 测试被默认 dtype=torch.bfloat16 静默降精度。

    - 若输入 q.dtype == torch.float32 且调用方未显式指定 dtype，则透传 dtype=torch.float32
      给原始真实 minwm.modeling.wan21.layers.attention.attention()。
    - 若输入为 bfloat16/float16 或调用方显式传了 dtype，则完全保持原始行为不变。
    - 不替换 SDPA/FlashAttention 算子，不修改 ./minWM/ 源码。
    """
    import importlib

    wan_attn_mod = importlib.import_module("minwm.modeling.wan21.attention")
    wan_attn_layer = importlib.import_module("minwm.modeling.wan21.layers.attention")

    orig_attention = wan_attn_layer.attention
    sig = inspect.signature(orig_attention)

    @functools.wraps(orig_attention)
    def _passthrough_attention(*args, **kwargs):
        bound = sig.bind_partial(*args, **kwargs)
        q = bound.arguments.get("q")
        if (
            isinstance(q, torch.Tensor)
            and q.dtype == torch.float32
            and "dtype" not in bound.arguments
        ):
            kwargs["dtype"] = torch.float32
        return orig_attention(*args, **kwargs)

    monkeypatch.setattr(wan_attn_layer, "attention", _passthrough_attention)
    monkeypatch.setattr(wan_attn_mod, "attention", _passthrough_attention)
    return orig_attention


def make_toy_causal_wan21(
    *,
    in_dim: int = 4,
    out_dim: int = 4,
    dim: int = 64,
    ffn_dim: int = 128,
    freq_dim: int = 32,
    text_dim: int = 32,
    text_len: int = 8,
    num_heads: int = 4,
    num_layers: int = 2,
    num_frame_per_block: int = 2,
    local_attn_size: int = -1,
    sink_size: int = 0,
    use_prope: bool = True,
    init_prope_nonzero: bool = True,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
):
    """直接实例化 ./minWM/ 中的真实 CausalWan21Model（缩微维度配置）。"""
    from minwm.modeling.wan21.causal import CausalWan21Model

    torch.manual_seed(seed)
    model = CausalWan21Model(
        model_type="t2v",
        patch_size=(1, 2, 2),
        text_len=text_len,
        in_dim=in_dim,
        dim=dim,
        ffn_dim=ffn_dim,
        freq_dim=freq_dim,
        text_dim=text_dim,
        out_dim=out_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        local_attn_size=local_attn_size,
        sink_size=sink_size,
        qk_norm=True,
        cross_attn_norm=True,
        use_prope=use_prope,
        num_frame_per_block=num_frame_per_block,
    )
    if init_prope_nonzero:
        gen = torch.Generator().manual_seed(seed + 1000)
        with torch.no_grad():
            # init_weights() 会将 head.head.weight 与 prope_o 零初始化，未加载预训练权重时
            # 模型输出恒为 0；此处赋予非零确定性权重以模拟已预训练模型，防止假通过。
            model.head.head.weight.normal_(0.0, 0.2, generator=gen)
            if model.head.head.bias is not None:
                model.head.head.bias.normal_(0.0, 0.05, generator=gen)
            if use_prope:
                for blk in model.blocks:
                    blk.self_attn.prope_o.weight.normal_(0.0, 0.2, generator=gen)
                    blk.self_attn.prope_o.bias.normal_(0.0, 0.05, generator=gen)
    return model.to(dtype=dtype)


def make_toy_bidirectional_wan21(
    *,
    in_dim: int = 4,
    out_dim: int = 4,
    dim: int = 64,
    ffn_dim: int = 128,
    freq_dim: int = 32,
    text_dim: int = 32,
    text_len: int = 8,
    num_heads: int = 4,
    num_layers: int = 2,
    use_prope: bool = True,
    init_prope_nonzero: bool = True,
    seed: int = 100,
    dtype: torch.dtype = torch.float32,
):
    """直接实例化 ./minWM/ 中的真实双向 Wan21Model（用于 DMD real_score / fake_score）。"""
    from minwm.modeling.wan21.model import Wan21Model

    torch.manual_seed(seed)
    model = Wan21Model(
        model_type="t2v",
        patch_size=(1, 2, 2),
        text_len=text_len,
        in_dim=in_dim,
        dim=dim,
        ffn_dim=ffn_dim,
        freq_dim=freq_dim,
        text_dim=text_dim,
        out_dim=out_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        qk_norm=True,
        cross_attn_norm=True,
        use_prope=use_prope,
    )
    if init_prope_nonzero:
        gen = torch.Generator().manual_seed(seed + 1000)
        with torch.no_grad():
            # init_weights() 会将 head.head.weight 与 prope_o 零初始化，未加载预训练权重时
            # 模型输出恒为 0；此处赋予非零确定性权重以模拟已预训练模型，防止假通过。
            model.head.head.weight.normal_(0.0, 0.2, generator=gen)
            if model.head.head.bias is not None:
                model.head.head.bias.normal_(0.0, 0.05, generator=gen)
            if use_prope:
                for blk in model.blocks:
                    blk.self_attn.prope_o.weight.normal_(0.0, 0.2, generator=gen)
                    blk.self_attn.prope_o.bias.normal_(0.0, 0.05, generator=gen)
    return model.to(dtype=dtype)


def make_camera_inputs(
    batch_size: int,
    num_frames: int,
    *,
    seed: int = 7,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """构造合法的 SE(3) 外参 viewmats [B, F, 4, 4] 与归一化内参 Ks [B, F, 3, 3]。"""
    gen = torch.Generator().manual_seed(seed)
    viewmats = torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4).repeat(batch_size, num_frames, 1, 1)
    Ks = torch.eye(3, dtype=torch.float32).view(1, 1, 3, 3).repeat(batch_size, num_frames, 1, 1)

    for b in range(batch_size):
        for f in range(num_frames):
            # 绕 Y/X/Z 轴小角度平滑旋转 + 平移，保证严格正交 det(R) = +1
            yaw = float(torch.empty(1).uniform_(-0.6, 0.6, generator=gen).item())
            pitch = float(torch.empty(1).uniform_(-0.3, 0.3, generator=gen).item())
            cy, sy = math.cos(yaw), math.sin(yaw)
            cp, sp = math.cos(pitch), math.sin(pitch)
            ry = torch.tensor([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=torch.float32)
            rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=torch.float32)
            viewmats[b, f, :3, :3] = ry @ rx
            viewmats[b, f, :3, 3] = torch.empty(3).uniform_(-1.5, 1.5, generator=gen)
            fx = float(torch.empty(1).uniform_(0.8, 1.4, generator=gen).item())
            fy = float(torch.empty(1).uniform_(0.8, 1.4, generator=gen).item())
            Ks[b, f, 0, 0] = fx
            Ks[b, f, 1, 1] = fy

    return viewmats.to(dtype=dtype), Ks.to(dtype=dtype)
