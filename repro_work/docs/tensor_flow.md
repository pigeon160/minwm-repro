# Wan2.1-1.3B (Action2V) 张量流与承重墙代码清单

> 严格基于 `./minWM/` 源码（commit `2a54f4da5ffc9676c02bb61aa1a2cb22a52a84ff`）梳理。以标准 4 步 DMD 推理配置（`configs/wan21/action2v/infer/stage3_ar_dmd.py`）为主轴，并标注因果 Teacher-Forcing 训练路径的关键差异。

---

## 1. 标准维度约定（Wan2.1-1.3B Action2V）

| 符号 | 含义 | 标准 4 步推理值 | 说明 |
| --- | --- | --- | --- |
| `B` | Batch Size | `1` | 推理与训练默认均为 1 |
| `T_pix` | 像素帧数 | `77` | Wan VAE 4× 时间压缩 + 首帧独立：$1 + (20 - 1) \times 4 = 77$ |
| `H_pix, W_pix` | 像素分辨率 | `480, 832` | Wan VAE 8× 空间压缩 → Latent `(60, 104)` |
| `F` | Latent 总帧数 | `20` | `num_frames=20` |
| `C` | Latent 通道数 | `16` | `in_dim=out_dim=16` |
| `H, W` | Latent 空间尺寸 | `60, 104` | `latent_shape=(16, 60, 104)` |
| `patch_size` | 3D Patch 尺寸 `(pt, ph, pw)` | `(1, 2, 2)` | 经 `Conv3d` 后网格 `(f, h, w) = (f, 30, 52)` |
| `frame_seqlen` | 单帧 Token 数 | `1560` | $30 \times 52 = 1560$ |
| `num_frame_per_block` | AR 因果块帧数 (`F_blk`) | `4` | 20 帧共切分为 `num_blocks = 5` 个因果块 |
| `L_blk` | 单因果块 Token 数 | `6240` | $4 \times 1560 = 6240$；整段 `seq_len = 20 * 1560 = 31200` |
| `T_txt, D_txt` | 文本序列长度与维度 | `512, 4096` | `Wan21TextEncoder`（`umt5-xxl`）输出后在 DiT 内 zero-pad 至 `512` |
| `dim, num_heads, head_dim` | Transformer 隐藏维 / 头数 / 头维 | `D, N_h, D_h` | `CausalWan21Model.__init__` 代码默认 `dim=2048, num_heads=16, num_layers=32`；实际 1.3B 参数（典型为 `dim=1536, num_heads=12, num_layers=30, head_dim=128`）由 `_from_pretrained` 读取 `Wan2.1-T2V-1.3B/config.json` 覆盖（待 Colab 实机核验） |

---

## 2. 完整数据流图（4 步 DMD 自回归推理 + PRoPE 相机注入）

```mermaid
flowchart TD
    A["评测样本输入 (Benchmark Item)
    文本描述 caption: str
    相机轨迹 trajectory: 如 'a*4,w*8,s*7'"] --> B1["潜空间噪声预处理 (LatentNoise)
    初始噪声 noise: [B, 20, 16, 60, 104] bf16"]
    A --> B2["相机轨迹预处理 (CameraTrajectory)
    外参矩阵 viewmats: [B, 20, 4, 4] bf16 (世界→相机 w2c)
    内参矩阵 Ks: [B, 20, 3, 3] bf16"]
    A --> B3["文本编码器 (Wan21TextEncoder / umt5-xxl)
    文本特征 context: 列表, 每项 [L_i, 4096] bf16"]

    B1 --> C["自回归生成主循环 (ARGenerationLoop.generate)
    初始化 3 套逐层 KV 缓存:
    自注意力/PRoPE 缓存: [B, 31200, N_h, D_h] bf16
    文本交叉注意力缓存: [B, 512, N_h, D_h] bf16"]
    B2 --> C
    B3 --> C

    C --> D["外层分块循环 (block_idx = 0..4, 共 5 块)
    切出当前 4 帧噪声: [B, 4, 16, 60, 104]
    切出对应相机参数: viewmats [B, 4, 4, 4], Ks [B, 4, 3, 3]"]

    D --> E["少步一致性采样器 (CMSolver.step, 4 步去噪)
    映射时间步 ← [1000, 750, 500, 250]
    当前时间步张量 timestep: [B, 4] fp32/int64"]

    E --> F["模型适配器 (Wan21Adapter.rollout_forward)
    维度重排 → list[[16, 4, 60, 104]] bf16"]

    F --> G["因果 DiT 前向 (CausalWan21Model._forward_inference)
    1. 3D 卷积切块嵌入 → x: [B, 6240, D] bf16
    2. 时间步嵌入与调制 → e0: [B, 4, 6, D] bf16
    3. 文本投影补零 → context: [B, 512, D] bf16
    4. 相机矩阵按空间网格广播展开 →
       viewmats: [B, 6240, 4, 4], Ks: [B, 6240, 3, 3]"]

    G --> H["堆叠因果 Transformer 层 (CausalWanAttentionBlock × 层数)"]

    subgraph PRoPE_SelfAttn ["因果自注意力层 (CausalWanSelfAttention — 双支路相机条件注入)"]
        H1["AdaLN 调制 + Q/K/V 线性投影 + QK-RMSNorm
        q, k, v: [B, 6240, N_h, D_h] bf16"] --> H2["主干 3D RoPE 支路
        按起始帧号应用增量 RoPE (causal_rope_apply)
        读写自注意力滑动窗口 kv_cache
        FA2 / SDPA → x_rope: [B, 6240, N_h, D_h]"]
        H1 --> H3["PRoPE 相机几何支路 (prope_qkv)
        构造射影矩阵 P = lift(K) @ viewmats
        对 Q 乘 P^T, 对 K/V 乘 P^-1
        读写独立相机缓存 prope_kv_cache
        FA2 / SDPA → 输出乘 P 反变换 (apply_fn_o)"]
        H2 --> H4["双支路残差融合
        out = self.o(x_rope) + self.prope_o(x_prope)
        输出形状: [B, 6240, D] bf16 (prope_o 零初始化)"]
        H3 --> H4
    end

    H --> H1
    H4 --> I["文本交叉注意力 (复用缓存文本 K/V)
    + 前馈网络 FFN + 因果输出头 + 还原空间块 (unpatchify)
    预测速度场 flow_pred: [B, 4, 16, 60, 104] bf16"]

    I --> J["预测干净潜变量并重加噪 (CMSolver.predict_x0 + renoise)
    循环 4 步得到当前块干净潜变量 clean_blk: [B, 4, 16, 60, 104] bf16"]
    J --> K["刷新缓存 (Wan21Adapter.rollout_refresh_cache)
    置时间步 t=0 无梯度前向, 用 clean_blk 覆写当前块 KV 缓存"]
    K -->|"进入下一因果块 (block_idx + 1)"| D
    K -->|"全部 5 块生成完毕"| L["释放所有 KV 缓存
    完整生成潜变量: [B, 20, 16, 60, 104] bf16"]
    L --> M["3D 因果 VAE 流式解码 (Wan21VAE.decode, 关闭 autocast)
    还原像素视频: [B, 77, 3, 480, 832] fp32 → 归一化至 [0, 1]"]
    M --> N["结果写入器 (ResultWriter)
    保存视频 {id}.mp4 (uint8) 与潜变量 {id}.latents.pt"]
```

### 2.1 关键张量与 Dtype 流转明细

| 阶段 | 张量名 | Shape | Dtype | 备注 |
| --- | --- | --- | --- | --- |
| 输入预处理 | `noise` | `[B, 20, 16, 60, 104]` | `bfloat16` | `LatentNoise` 按 `inference.dtype` 生成 |
| 相机预处理 | `viewmats`, `Ks` | `[B, 20, 4, 4]`, `[B, 20, 3, 3]` | `bfloat16` | OpenCV w2c 矩阵；`parse_trajectory` 先在 `float32` 求逆再转 `runtime.dtype` |
| 文本编码 | `context` | `list[Tensor[L_i, 4096]]` | `bfloat16` | `Wan21TextEncoder` 去除 padding 行，DiT 内部补零至 `512` |
| Patchify | `x` | `[B, 6240, D]`（推理单块） | `bfloat16` | 双向 SFT 为 `[B, 31200, D]`；因果 TF 训练拼 `[clean \| noisy]` 为 `[B, 62400, D]` |
| 时间步调制 | `e0` | `[B, 4, 6, D]`（推理单块） | `bfloat16` | `t.float()` 经 `sinusoidal_embedding_1d` 后 `.type_as(x)` |
| 相机展开 | `viewmats`, `Ks` | `[B, 6240, 4, 4]`, `[B, 6240, 3, 3]` | `bfloat16` | 按空间 `(30, 52)` 广播复制每帧矩阵；TF 训练拼接为 `[vm, vm]` 长度 `62400` |
| KV Cache | `kv_cache[i]["k"/"v"]`, `prope_kv_cache[i]["k"/"v"]` | `[B, 31200, N_h // sp, D_h]` | `bfloat16` | `local_attn_size=20` 时容量 `20 * 1560 = 31200`；超出时保留 `sink_size` 帧并左移驱逐 |
| Cross-Attn Cache | `crossattn_cache[i]["k"/"v"]` | `[B, 512, N_h, D_h]` | `bfloat16` | 首步计算文本 K/V 后设 `is_init=True` 复用，不参与 SP 头切分 |
| VAE 解码输出 | `video` | `[B, 77, 3, 480, 832]` | `float32` | `Wan21VAE.decode` 禁用 autocast，输出 `.float().clamp_(-1, 1)`，Loop 内映射至 `[0, 1]` |

### 2.2 训练态（Teacher Forcing）与推理态（KV Cache）核心差异

1. **序列构造**：训练态 `_forward_train` 传入 `clean_x` 与 `x`（noisy），在 token 维拼接为 `[clean_x | x]`（长度 `2 * 31200 = 62400`），`viewmats`/`Ks` 同步自拼接为 `[vm, vm]` / `[ks, ks]`，`clean_x` 对应时间步 `aug_t = 0`。
2. **注意力算子**：训练态调用 `torch.compile(flex_attention, dynamic=False)` 配合 `_prepare_teacher_forcing_mask` 构造的块稀疏 `BlockMask`（长度向上补齐至 128 的倍数）；推理态无 `BlockMask`，改用滑动窗口 KV Cache + `flash_attention` / SDPA。
3. **输出切片**：训练态在所有 `blocks` 结束后丢弃前半段 clean tokens（`x = x[:, x.shape[1] // 2 :]`），仅对 noisy 半段计算 `CausalHead` 与 loss。

---

## 3. 承重墙代码清单（Top 5 核心文件，严格对齐 `REPRO_SPEC.md`）

> 严格限制在 5 个最核心文件内，一一对应 `REPRO_SPEC.md` 要求的 5 项核心机制，全部行号已从 `./minWM/` 真实源码核对。

| # | 核心机制 | 真实文件路径 | 核心类 / 函数与精确行号 | 承重职责 |
| --- | --- | --- | --- | --- |
| 1 | **3D Causal VAE 流式切片缓存** | [minwm/modeling/wan21/vae.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/vae.py) | `CausalConv3d` (`L16-L41`), `Resample.forward` (`L106-L120+`), `Wan21VAE_.encode/decode/cached_decode/clear_cache` (`L540-L620`), `Wan21VAE` (`L649-L731`) | 时间因果 3D 卷积（`CACHE_T=2`），在 `_feat_map` / `_enc_feat_map` 中维护逐层切片缓存；实现首帧独立 + 4× 时间流式编解码（`1 + (F-1)*4`）与 16 通道固定 `mean/std` 归一化。 |
| 2 | **DiT 相机/动作条件注入层** | [minwm/modeling/common/prope.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/common/prope.py) | `prope_qkv` (`L42-L111`), `_prepare_apply_fns_all_dim` (`L114-L178`), `_apply_tiled_projmat` (`L181-L198`) | 射影位置编码核心：归一化相机内参并构造 4×4 射影矩阵 $P = \text{lift}(K) \cdot V$ 及其逆 $P^{-1}$，以 4 维块对角变换作用在 Q（$P^T$）、K/V（$P^{-1}$），并返回输出反变换闭包 `apply_fn_o`（$P$），实现相对相机几何不变性。 |
| 3 | **Block-wise Causal Attention Mask** | [minwm/modeling/wan21/causal.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/causal.py) | `CausalWan21Model`: `_prepare_blockwise_causal_attn_mask` (`L196-L248`), `_prepare_teacher_forcing_mask` (`L251-L332`), `_forward_inference` (`L390-L526`), `_forward_train` (`L528-L761`) | 因果 DiT 主干：使用 `_compile=True` 构造块稀疏 TF `BlockMask`（避免 29 GiB 稠密 OOM）；按空间网格广播帧级 `viewmats`/`Ks` 至 token 级（`L465-L485`, `L648-L668`）；在 TF 训练中拼接 `[clean \| noisy]` 并于块结束后截断前半段。 |
| 4 | **Rolling KV Cache 更新与 3D RoPE 位置索引** | [minwm/modeling/wan21/blocks.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py) | `_get_flex_attention` (`L20-L36`), `CausalWanSelfAttention.forward` (`L154-L469`) | 因果自注意力承重墙：以 `start_frame=current_start // frame_seqlen` 计算增量 3D RoPE（`L329-L335`）；实现滑动窗口 KV Cache 滚动与 `sink_tokens` 保留驱逐（`L342-L369`）；在训练自滚动时通过 `roped_k.detach()` 写入缓存并 out-of-place 拼接实现截断 BPTT（`L371-L391`）；并行维护 `prope_kv_cache`（`L395-L443`）并通过零初始化 `self.prope_o` 残差融合（`L465-L467`）。 |
| 5 | **蒸馏 Loss 与梯度截断逻辑** | [minwm/engine/training/recipes/ar_dmd.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/engine/training/recipes/ar_dmd.py) | `ARDMDRecipe._generator_step` (`L327-L378`), `_critic_step` (`L380-L430`), `compute_kl_gradient` (`L551-L592`), `dmd_generator_loss` (`L595-L616`), `dmd_critic_loss` (`L619-L642`) | Stage 3 非对称 DMD 蒸馏核心：`_generator_step` 在 `torch.no_grad()` 下用冻结 `real_score`（CFG）与 `fake_score` 计算归一化 KL 梯度，通过 `dmd_generator_loss` 中 `(generator_output - kl_gradient).detach()` 构造截断目标仅反传 `generator`；`_critic_step` 在 `torch.no_grad()` 下自滚动生成样本，仅更新 `fake_score`。 |

> **配套桥接与推理循环参考**（非承重核心但贯穿调用链）：[minwm/engine/inference/loop.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/engine/inference/loop.py#L229-L400)（`ARGenerationLoop.generate`）与 [minwm/modeling/wan21/adapter.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/adapter.py#L98-L334)（`Wan21Adapter` 张量排布桥接与三套 Cache 分配）。
