# Paper-vs-Code 源码算法审计报告（Wan2.1-1.3B Action2V）

> **审计基准**：
> - **上游代码**：`./minWM/`（commit `2a54f4da5ffc9676c02bb61aa1a2cb22a52a84ff`，v0.2 重构版），严格只读。
> - **对照论文原文**（均已自动拉取 HTML 原文至 `.gitignore` 忽略目录 `repro_work/docs/refs/` 并核验标题匹配）：
>   1. **minWM 主论文**：*minWM: A Full-Stack Open-Source Framework for Real-Time Interactive Video World Models*（`arXiv:2605.30263v2`，22 Sep 2026）
>   2. **PRoPE**：*Cameras as Relative Positional Encoding*（`arXiv:2507.10496v2`，13 Nov 2025）
>   3. **Causal Forcing**：*Causal Forcing: Autoregressive Diffusion Distillation Done Right for High-Quality Real-Time Interactive Video Generation*（`arXiv:2602.02214`）
>   4. **Causal Forcing++**：*Causal Forcing++: Scalable Few-Step Autoregressive Diffusion Distillation for Real-Time Interactive Video Generation*（`arXiv:2605.15141`）
> - **实测对照**：Phase 2 Colab L4 / A100 验收基线（详见 [phase2_summary.md](file:///home/pigeon/ml-week/minwm_workspace/repro_work/docs/phase2_summary.md)）。

---

## 一、PRoPE 相机位姿注入与双套 KV Cache 审计

### 1.1 论文公式 vs 源码实现对照

| 审计维度 | 论文原文描述（节号/公式号） | 源码真实实现（`文件路径:行号` + 核心 Shape） | 差异定性与影响 |
| --- | --- | --- | --- |
| **注意力支路结构** | **单支路替换**：minWM `Sec. 2.1` 与 PRoPE `Sec. 3.4 Eq. (17)-(19)` 定义将单次 Self-Attention 的 head_dim 拆分为两半：$D_t^{\mathrm{PRoPE}} = \mathrm{diag}(I_{d/8} \otimes \widetilde{P}_{i(t)},\, \mathrm{RoPE}_{d/4}(x_t),\, \mathrm{RoPE}_{d/4}(y_t))$，在单次注意力中同时编码相机与 2D 空间位置。 | **双支路并行残差**：[blocks.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L149-L152) (`__init__`) 与 [blocks.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L193-L216), [L391-L468](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L391-L468)：共享 Q/K/V 线性投影与 QK-RMSNorm，**支路 1** 保留 Wan2.1 原生 3D RoPE（T/H/W）+ `self.o`；**支路 2** 走全维度 PRoPE 独立做一次 Attention，输出经 `apply_fn_o` 后再经**零初始化的 `self.prope_o`**（`nn.Linear(dim, dim)`）加回主干：`out = self.o(x_rope) + self.prope_o(apply_fn_o(x_prope))`。 | **重大结构差异**：双支路设计避免了破坏 Wan2.1 预训练 3D RoPE 先验，使 Stage 0 初始化严格等价于原 T2V 模型；代价是**自注意力算力翻倍（2× Attention）且推理 KV Cache 显存翻倍**。 |
| **head_dim 变换维度** | PRoPE `Eq. (18)` 仅对前半 `d/2` 维施加 $I_{d/8} \otimes \widetilde{P}_{i(t)}$，后半 `d/2` 维施加 2D RoPE。 | [prope.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/common/prope.py#L114-L178) (`_prepare_apply_fns_all_dim`) 对**全部 `head_dim=128` 维**施加 32 个 $4\times 4$ 射影块（$I_{d/4} \otimes P$，`transforms_q/kv/o` 均为 `head_dim`），**不包含 2D RoPE**（参数 `patches_x/y, image_width/height, coeffs_x/y` 均未使用）。 | **实现简化**：因为主干支路已承担 3D RoPE，PRoPE 支路专职相机射影几何。 |
| **内参矩阵 `Ks` 归一化与主点处理** | minWM `Sec. 2.1` 与 PRoPE `Eq. (20)` 写作 $\widetilde{P}_i = \begin{bmatrix} K_i & 0 \\ 0 & 1 \end{bmatrix} T_i^{cw}$，其中 $K_i$ 含焦距 $(f_x, f_y)$ 与主点 $(c_x, c_y)$。 | [camera.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/processors/camera.py#L159-L196) 默认构造归一化常量内参 `fx=fy=cx=cy=0.5`（`Ks: [B, F, 3, 3]`）；进入 [prope.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/common/prope.py#L133-L141) 后，**强制把主点清零**（`Ks_norm[..., 0, 2] = 0`, `Ks_norm[..., 1, 2] = 0`），仅保留对角焦距 `fx, fy`，且未再除以 `image_width/height`。 | **隐蔽工程口径**：上游默认假设输入 `Ks` 已归一化，且强制居中主点；若未来接入非对称主点或像素级 `Ks`（未除以 W/H），会直接破坏几何尺度。 |
| **外参 `viewmats` 坐标系与展开** | `Sec. 2.1` 要求 world-to-camera $T_i^{cw} \in SE(3)$。 | [camera.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/processors/camera.py#L95-L156) 按 OpenCV 约定（`+Z` 前、`+X` 右、`-Y` 上，每步平移 `0.08`、旋转 `3.0°`）先累乘 `c2w`，再 `np.linalg.inv` 求逆得 `w2c`（首帧恒为单位阵 $I_4$）；在 [causal.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/causal.py#L465-L485) 将帧级 `[B, F_blk, 4, 4]` 按空间网格 `(30, 52)` 广播展开为 token 级 `[B, L_blk, 4, 4]`（`L_blk=6240`）。 | **与论文一致**：矩阵求逆在 `float32` 完成，进入模型后转为 `bfloat16`。注意 `prope.py:L147-L153` 中 `_invert_SE3` 与 `P_inv` 直接在 `viewmats.dtype`（`bf16`）下计算。 |
| **Q/K/V 与输出变换方向** | minWM `Sec. 2.1`：$\mathrm{Attn}_{\mathrm{PRoPE}}(Q,K,V) = D \odot \mathrm{Attn}(D^\top \odot Q,\, D^{-1} \odot K,\, D^{-1} \odot V)$。 | [prope.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/common/prope.py#L147-L178)：$P = \mathrm{lift}(K_{\text{norm}}) \cdot V_{cw}$；`Q` 乘 $P^\top$，`K` 和 `V` 乘 $P^{-1}$，Attention 输出经 `apply_fn_o` 乘 $P$；实现见 `_apply_tiled_projmat`（`einsum("bcij,bncpkj->bncpki")`，[L181-L198](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/common/prope.py#L181-L198)）。 | **公式完全一致**：对任意两 token $(t_1, t_2)$，点积为 $(P_1^\top q_1)^\top (P_2^{-1} k_2) = q_1^\top (P_1 P_2^{-1}) k_2$，严格满足相对射影不变性。 |

### 1.2 从代码推导：为何单卡推理必须维护双套 KV Cache（`10.781 GiB` 显存账单）

在 [adapter.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/adapter.py#L181-L264)（`Wan21Adapter.rollout_init_cache`）与 [blocks.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L379-L443) 中，每层 Transformer 必须同时维护 `kv_cache` 与 `prope_kv_cache` 两套独立缓存，**物理上无法合并复用**：
1. **Key 空间不可复用**：主干 `kv_cache[i]["k"]` 存的是经过 3D RoPE 绝对时间/空间旋转后的 `roped_k`；而 PRoPE `prope_kv_cache[i]["k"]` 存的是**未经 3D RoPE、但经 $P^{-1}$ 射影逆变换**后的 `k_p`。
2. **Value 空间也不可复用**：主干 `kv_cache[i]["v"]` 存的是原始投影 `v`；而 PRoPE 按照 GTA 形式对 Value 也施加了相机逆变换 $v_p = P^{-1} v$（[prope.py:L109](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/common/prope.py#L109)），因此 `prope_kv_cache[i]["v"]` 必须独立缓存。
3. **显存账单精确推导**（`Wan2.1-1.3B`：`num_layers=30`, `num_heads=12`, `head_dim=128`, `local_attn_size=20`, `frame_seqlen=30×52=1560`, `kv_size=31200`, `dtype=bf16` = 2 bytes）：
   - 单个缓存张量 `[1, 31200, 12, 128]` 原始大小：$31200 \times 12 \times 128 \times 2 = 95,846,400\text{ B} = 91.406\text{ MiB}$；
   - PyTorch CUDA 分配器按 `2 MiB` 对齐，单张量实际占 **`92.0 MiB`**；
   - 双套缓存共 $30\text{ 层} \times 2\text{ 套} \times 2\text{ (K/V)} = 120$ 个张量：
     - 原始合计：$120 \times 91.406\text{ MiB} = 10,968.75\text{ MiB} = \mathbf{10.712\text{ GiB}}$；
     - 对齐合计：$120 \times 92.0\text{ MiB} = 11,040\text{ MiB} = \mathbf{10.781\text{ GiB}}$（与 Phase 2 L4 实测 `sanity_report.json` 中的 `total_cache_gib_aligned: 10.781` 逐字节吻合）。
   - 此外每层还分配了 `crossattn_cache`（`[1, 512, 12, 128]` × 2 × 30 ≈ `0.09 GiB`，占比极小）。

---

## 二、因果块注意力与滑动窗口等价性审计

### 2.1 训练态 `flex_attention` 块掩码 vs 推理态 Rolling KV Cache

| 维度 | 训练态（Teacher Forcing `BlockMask`） | 推理态（Rolling KV Cache） | 等价性结论 |
| --- | --- | --- | --- |
| **代码位置** | [causal.py:L251-L332](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/causal.py#L251-L332) (`_prepare_teacher_forcing_mask`) + [blocks.py:L278-L312](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L278-L312) | [blocks.py:L326-L444](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L326-L444) (`CausalWanSelfAttention.forward`) + [adapter.py:L206-L212](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/adapter.py#L206-L212) | — |
| **序列构造** | 拼接 `[clean_x \| noisy_x]`，长度 `2 × F × frame_seqlen`（20 帧全分辨率为 `62400`，pad 至 128 倍数 `62464`）；`clean_x` 时间步 `aug_t = 0`。 | 逐块输入当前块 `noisy_block`（4 帧 `6240` tokens），4 步去噪完成后调用 `rollout_refresh_cache` 以 `t=0` 覆写该块干净 KV。 | `≤ 20` 帧内数学等价（Phase 2 本地不变量测试已验）。 |
| **注意力可见范围** | clean 块看自身及所有前置 clean 块；noisy 块 $b$ 看**所有**前置 clean 块 $[0, b-1]$ + 当前 noisy 块 $b$。**注意：`_prepare_teacher_forcing_mask` 函数签名中无 `local_attn_size` 参数！** | `use_local_window=True` 时缓存容量锁定 `kv_size = local_attn_size * frame_seqlen`（20 帧 = `31200`）；`win_start = max(0, le - self.max_attention_size)`。 | **`≤ 20` 帧严格等价；`> 20` 帧存在结构性不匹配！** |
| **位置编码（3D RoPE）** | 对 `clean` 和 `noisy` 两半分别从帧 `0..F-1` 应用 `rope_apply`（[blocks.py:L278-L285](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L278-L285)）。 | 按 `start_frame = current_start // frame_seqlen` 应用 `causal_rope_apply`（[blocks.py:L329-L335](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L329-L335)），帧索引随生成单调递增（即使发生 KV 驱逐，`start_frame` 仍用全局帧号）。 | 跨 20 帧后全局 RoPE 帧号持续增长（受限于 `rope_params` 预计算上限 `1024` 帧），属于外推区间。 |

### 2.2 跨过 `local_attn_size=20` 时的边界行为与隐蔽 Bug 风险

1. **驱逐逻辑与训练-推理窗口失配**：
   - 当推理长度超过 `local_attn_size=20`（如第 6 个块，帧 20–23，`current_end = 24 * 1560 = 37440 > kv_size = 31200`）时，[blocks.py:L342-L361](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L342-L361) 与 [L398-L417](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L398-L417) 会触发原地左移驱逐（`n_evict = 6240`，保留 `sink_size=0` 帧，将原 `[6240:31200]` 搬移到 `[0:24960]`，再把新块写入 `[24960:31200]`）。
   - **关键偏差**：训练态 `_prepare_teacher_forcing_mask` 从未施加局部滑动窗口限制（仅未使用的 `_prepare_blockwise_causal_attn_mask` 接收了 `local_attn_size`），且训练固定为 20 帧；因此跨过 20 帧后的驱逐与 `sink_size=0`（无首帧锚定）属于零样本外推，这也是 Phase 4 长程漂移压力测试的核心观察点。
2. **硬编码 `1560` 陷阱（非标准分辨率失效）**：
   - [blocks.py:L138](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L138)：
     ```python
     self.max_attention_size = 31200 if local_attn_size == -1 else local_attn_size * 1560
     ```
   - 该行将 `frame_seqlen` 硬编码为 `1560`（仅对 `480×832` 正确）。若以低分辨率（例如 `256×448`，`frame_seqlen = 16×28 = 448`）做推理，而 `kv_size = local_attn_size * frame_seqlen = 8960`，则 `max_attention_size = 31200` 远大于 `kv_size`，导致窗口截断判断仅由 `kv_size` 驱动；反之若用于更高分辨率（`frame_seqlen > 1560`），`win_start = max(0, le - self.max_attention_size)` 会把有效上下文错误截断到不足 20 帧。
3. **跨块 4 步去噪中的 KV Cache 覆写细节**：
   - 在同一块的第 1–4 步去噪中，每一步 `current_end` 相同（`current_end == global_end_index`），因此第 2–4 步走 `else` 分支直接原地覆写同一段 `[ls:le]`，不会重复触发驱逐；4 步结束后 `rollout_refresh_cache` 再以 `t=0` 用干净块 `clean` 覆写同一段 `[ls:le]`。逻辑闭环无重复驱逐 Bug。

---

## 三、Flow Matching 调度与 4 阶段训练链路审计

### 3.1 `FlowMatchingScheduler` 与隐蔽超参核对

| 项目 | 源码位置 | 真实实现与关键数值 | 风险/备注 |
| --- | --- | --- | --- |
| **Shift 变换公式** | [schedulers.py:L86-L108](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/sampling/schedulers.py#L86-L108) | $\sigma' = \frac{s \cdot \sigma}{1 + (s - 1)\sigma}$，$s = \text{shift} = 5.0$；前向加噪 $x_t = (1-\sigma)x_0 + \sigma\epsilon$，速度目标 $v = \epsilon - x_0$，反推 $x_0 = x_t - \sigma v$（[L201-L247](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/sampling/schedulers.py#L201-L247)）。 | 全部 `pred_x0_from_flow` 默认在 **`float32`** 计算后再转回原 dtype。 |
| **`sigma_min` 与 `extra_one_step`** | [schedulers.py:L67-L100](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/sampling/schedulers.py#L67-L100) | 类默认 `sigma_min = 0.003/1.002`, `extra_one_step = False`；但 Wan2.1 **全部 5 个训练配置与 `CMSolver.from_config`** 均显式覆写为 `sigma_min = 0.0`, `extra_one_step = True`（生成 `1001` 点去掉末尾 `0`）。 | 源码注释明确警告：若遗漏此覆写，低噪声段 $\sigma$ 会偏离 2–3×，导致 DMD score 分布失配。 |
| **4 步蒸馏时间网格映射** | [samplers.py:L26-L48](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/engine/inference/samplers.py#L26-L48) (`resolve_denoising_steps`) | 原始网格 `[1000, 750, 500, 250]` 经 `warp_denoising_step=True` 索引 `cat(scheduler.timesteps, [0])[1000 - raw]`，在 `shift=5.0` 下映射为非线性高噪声偏置时间步 `[1000.0, 937.5, 833.33, 625.0]`。 | 推理与 Stage 2a/3 训练共用同一函数，消除漂移。 |
| **训练时间步采样与权重** | [schedulers.py:L190-L199](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/sampling/schedulers.py#L190-L199), [L104-L108](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/sampling/schedulers.py#L104-L108); [flow.py:L96-L119](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/processors/flow.py#L96-L119) | 均匀采样索引区间 `[0.02N, 0.98N)`（即 `[20, 980)`）；Loss 乘以以中点为中心的钟形权重 `weights = exp(-2*((t - N/2)/N)^2)`（减最小值后归一化均值为 1）。AR 阶段 `FlowNoise(uniform_across_frames=False, num_frame_per_block=4)` 使每 4 帧因果块共享同一时间步。 | 论文 `Sec. 2.2` 未提及 `[20, 980)` 截断与钟形权重，属于 Wan 底座继承的隐蔽超参。 |

### 3.2 4 阶段（5 配置）训练链路与论文超参对照

| 阶段 | 论文对应（`2605.30263`） | 源码 Config & Recipe | 模型角色与权重流转 | 论文声称超参 (`Sec. 3.1`) | 源码 Config 实际超参 |
| --- | --- | --- | --- | --- | --- |
| **Stage 0: Bi-SFT** | `Sec. 2.1` | `stage0_bi_sft.py` / `BiSFTRecipe` | `Wan21Model(use_prope=True)` ← `Wan2.1-T2V-1.3B`（`prope_o` 零初始化） | `bs=32, lr=2e-6, 5K steps` | `max_steps=10_000, lr=2e-6, betas=(0.0, 0.999), wd=0.01`, `FlowMatchingLoss`, 全局共享时间步 |
| **Stage 1: AR-TF** | `Sec. 2.2 Stage 1` | `stage1_ar_tf.py` / `ARTFRecipe` | `CausalWan21Model(F_blk=4, win=20)` ← Stage 0 `model.pt` | `bs=32, lr=2e-6, 4K steps` | `max_steps=10_000, lr=2e-6, betas=(0.0, 0.999), wd=0.01`, `CleanContextNoiseAug(max_timestep=0)`（纯干净上下文） |
| **Stage 2a: AR-ODE** | `Sec. 2.2 Stage 2(a) Eq. (1)` | `stage2_ar_ode.py` / `ARODERecipe` | `CausalWan21Model` ← Stage 1 `model.pt`；数据为离线 48 步 PF-ODE 轨迹 LMDB (`N=6`) | `bs=32, lr=2e-6, 2K steps` | `max_steps=10_000, lr=2e-6`, **`betas=(0.9, 0.999)`**（唯一使用 `beta1=0.9` 的阶段！）, `ODERegressionLoss`（$x_0$ 空间 MSE） |
| **Stage 2b: AR-CD** | `Sec. 2.2 Stage 2(b) Eq. (2)` | `stage2_ar_cd.py` / `ARCDRecipe` | `student` + 冻结 `teacher` + 冻结 `ema`（三份 1.3B 均由 Stage 1 初始化） | 同 Stage 2（无离线 ODE 数据） | `discrete_cd_n=50, guidance_scale=3.0, ema_decay=0.99, include_terminal_pair=True`, `lr=2e-6, betas=(0.0, 0.999)` |
| **Stage 3: AR-DMD** | `Sec. 2.2 Stage 3 Eq. (3)` | `stage3_ar_dmd.py` / `ARDMDRecipe` | `generator` & `generator_ema` ← Stage 2；`real_score`（冻结）& `fake_score`（可训，双向 `Wan21Model`）← Stage 0 | `bs=32, lr=2e-6, 200 steps` | `max_steps=10_000`, `gen_lr=2e-6`, `critic_lr=4e-7`（1/5）, `dfake_gen_update_ratio=5`, `guidance_scale=3.0`, **`cfg_base="cond"`**（有效 CFG=4.0！）, `score_timestep_clip=(20, 980)`, `generator_ema_decay=0.99, generator_ema_start_step=200` |

> **关键公式细节（`ar_dmd.py:L530-L617`）**：
> 1. **CFG 基准偏移**：`stage3_ar_dmd.py:L142` 指定 `cfg_base="cond"`，使 [ar_dmd.py:L546-L547](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/engine/training/recipes/ar_dmd.py#L546-L547) 计算 `v_cond + 3.0 * (v_cond - v_uncond) = v_uncond + 4.0 * (v_cond - v_uncond)`，实际引导强度比标准 CFG 高 `1.0`。
> 2. **KL 梯度归一化与截断**：[compute_kl_gradient](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/engine/training/recipes/ar_dmd.py#L551-L592) 以 `(fake_x0 - real_x0) / mean(|generator_output - real_x0|)` 归一化并用 `torch.nan_to_num` 兜底；[dmd_generator_loss](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/engine/training/recipes/ar_dmd.py#L595-L616) 在 `float32` 下计算 `0.5 * MSE(x, (x - kl_grad).detach())`，仅将梯度回传给 `generator`。

### 3.3 强制高精度（`fp32` / `fp64`）模块清单

| 模块 / 计算 | 代码位置 | 强制精度 | 说明 |
| --- | --- | --- | --- |
| `sinusoidal_embedding_1d` | [rope.py:L11-L24](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/layers/rope.py#L11-L24) | **`float64`** | 时间步正弦编码先 `fp64` 计算再 `.type_as(x)` |
| `rope_params` / `rope_apply` / `causal_rope_apply` | [rope.py:L39-L111](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/layers/rope.py#L39-L111) | **`float64` (complex128)** | 复数旋转全程在 `fp64` 下完成，结束后转回 `bf16` |
| `WanRMSNorm` (`RMSNorm`) | [norm.py:L45-L49](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/common/norm.py#L45-L49) | **`float32`** | `self._norm(x.float()).type_as(x)` |
| `pred_x0_from_flow` / `dmd_generator_loss` / `dmd_critic_loss` | [schedulers.py:L228-L247](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/sampling/schedulers.py#L228-L247), [ar_dmd.py:L614-L640](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/engine/training/recipes/ar_dmd.py#L614-L640) | **`float32`** | $x_0$ 换算与所有蒸馏/回归 Loss 均强制 `fp32` |
| `Wan21VAE.decode` | [vae.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/vae.py#L649-L731) | **禁用 autocast → `float32`** | 输出 `.float().clamp_(-1, 1)`，避免 `bf16` 解码色偏 |
| `parse_trajectory` (`np.linalg.inv`) | [camera.py:L153-L155](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/processors/camera.py#L153-L155) | **`float32`** | 矩阵求逆在 CPU `fp32` 完成；但 `prope.py` 内 `P_inv` 随输入 dtype（`bf16`）计算 |

---

## 四、论文 vs 重构版代码与 Phase 2 实测工程 Diff

| # | 差异项 | 论文 / `v0.1-legacy` 行为 | 当前 `./minWM/` (v0.2) 或 Phase 2 实测行为 | 工程影响与我方对策 |
| --- | --- | --- | --- | --- |
| 1 | **DMD self-rollout 的 `prope_kv_cache` 开关** | `stage3_ar_dmd.py:L130-L134` 披露：`v0.1-legacy` 的 `SelfForcingPipeline` 从未分配 `prope_kv_cache`，导致 DMD self-rollout 阶段 PRoPE 残差被静默关闭。 | v0.2 在 `configs/wan21/action2v/train/stage3_ar_dmd.py:L134` 显式开启 `self_rollout_use_prope_cache=True`。 | v0.2 修复了旧版 DMD 自滚动丢失相机条件的隐患，但单卡显存压力进一步增大。 |
| 2 | **官方 `stage3_ar_dmd/model.pt` 无 EMA 键** | `configs/wan21/action2v/infer/stage3_ar_dmd.py:L11` 默认 `prefer_ema=True`；`train/stage3_ar_dmd.py:L144` 设 `generator_ema_start_step=200`。 | Phase 2 实测官方 `model.pt` 顶层键仅含 `["generator"]`（无 `generator_ema`）；因论文 Stage 3 仅训 200 步即结束，[formats.py:L102-L107](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/engine/checkpoint/formats.py#L102-L107) 自动回退加载 `generator`。 | 非 Bug，但复现日志必须显式记录实际加载键名，避免误以为加载了 EMA 权重。 |
| 3 | **上游 `BaseInferencer` 常驻 `umt5-xxl` 致 L4 OOM** | 论文在单卡 A800 (80GB) 评测（`Table 1`），无显存瓶颈。 | [inferencer.py:L213](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/engine/inferencer.py#L213) 将 `umt5-xxl`（`10.582 GiB`）常驻 GPU；叠加 DiT (`2.775 GiB`) + 双套 KV Cache (`10.781 GiB`) + VAE (`0.236 GiB`) ≈ `24.37 GiB`，**直接击穿 Colab L4 (`22.03 GiB`)**。 | 我方 `repro_work/colab/` 统一默认将 `umt5-xxl` 卸载至 CPU，仅保留 `generator` + `vae` + 双套缓存于 L4，实测峰值压至 `15.49 GiB`。 |
| 4 | **无 `flash-attn` 时的 `sdpa_fallback` 边界** | `README.md` 与论文均基于 `flash-attn`（FA2/FA3）评测 `Table 1`（A800 首块延迟 `1.137 s`）。 | Colab PyTorch `2.14.1+cu130` 无预编译 `flash-attn`，[layers/attention.py:L194-L206](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/layers/attention.py#L194-L206) 回退至 `F.scaled_dot_product_attention`（不传 `q_lens/k_lens`，且吞掉 `window_size`）。推理态因 `kv_cache` 已手动切片，语义正确；但延迟与 FA2 存在差距。 | 严禁源码编译 `flash-attn`；Profiling 报告需显式标注后端为 `sdpa_fallback`，并与论文 `1.137 s` 对比时注明硬件与算子差异。 |
| 5 | **视频写出接口 `torchvision.io.write_video` 移除** | [inferencer.py:L433](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/engine/inferencer.py#L433) 硬依赖 `from torchvision.io import write_video`。 | Colab 新版 `torchvision` 已移除 `write_video`，直接调用上游 `ResultWriter` 必崩。 | 已由我方 `repro_work/colab/video_io.py` 封装回退至 `imageio(libx264)`（不改上游源码）。 |
| 6 | **TTFT 评测口径差异（论文 Table 1 vs 端到端）** | 论文 `Table 1` 明确标注 `VAE-related time is excluded`，且仅计首块去噪延迟（Wan2.1 Few-step AR 单卡 A800 = `1.137 s`），未含 `umt5-xxl` 编码与 3D VAE 解码。 | 实际交互世界模型用户感知延迟（端到端 TTFT）需包含文本编码 + 首 Block 4 步去噪（+ 缓存刷新）+ 首块 VAE 解码。 | Phase 3 `profile_wan21.py` 显式输出**双口径 TTFT**（去噪口径对齐 Table 1 + 端到端口径）。 |
| 7 | **仓库重构与训练步数/Batch Size 口径** | 论文 `Sec. 3.1` 写 Wan2.1 有效 `bs=32`、各阶段 `5K / 4K / 2K / 200` 步；`v0.1-legacy` 为三棵独立目录树。 | v0.2 重构为统一 `minwm/` 包；所有训练 config 默认 `batch_size=1`（靠多卡 DP/梯度累积凑 `bs=32`）、`max_steps=10_000` 占位，且训练模式依赖 `lmdb`。 | 复现训练时切勿照搬 config 中的 `max_steps=10_000`，应以论文 `Sec. 3.1` 步数与 `Sec. 3.3` 最小 `bs >= 16` 结论为准。 |

---

## 五、未确认项清单

| 编号 | 项目 | 源码实测值 / 现状 | 待确认问题 |
| --- | --- | --- | --- |
| **U1** | `Wan2.1-T2V-1.3B` 论文 `Table 1`（`1.137 s`）是否包含首块 `rollout_refresh_cache`（第 5 次前向） | 源码 `ARGenerationLoop.generate` 每个块执行 **4 次去噪前向 + 1 次 `t=0` cache refresh 前向**（共 5 次 DiT 前向/块）；论文 `Table 1` 仅说明 `VAE-related time is excluded`，未明确首块计时截点在 `sampler.step` 结束还是 `rollout_refresh_cache` 之后。 | 在 `profile_wan21.py` 中分别记录 `block0_denoise_ms`（4 次前向）与 `block0_denoise_plus_refresh_ms`（5 次前向），上卡实测后与 `1.137 s` 双口径对照。 |
| **U2** | `prope.py` 中 `P_inv` 在 `bfloat16` 下求逆的长程数值误差 | [prope.py:L149-L153](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/common/prope.py#L149-L153) 在 `bf16` 下计算 `_invert_SE3(viewmats)` 与 `_invert_K(Ks_norm)`，未强制升精度至 `fp32`。 | 长轨迹（如平移累积 > 10 单位）下 `bf16` 矩阵乘法精度衰减是否诱发相机漂移，留待 Phase 4 压力测试观测。 |
| **U3** | 跨 `local_attn_size=20` 帧时的真实视觉退化拐点 | 源码在帧数 > 20 时触发 `sink_size=0` 硬驱逐，且训练态从未见过窗口截断。 | Phase 3 先用 `--frame-sweep 8,12,20,28` 测显存与延迟拐点；视觉漂移拐点留待 Phase 4 超长 Rollout 实测。 |
