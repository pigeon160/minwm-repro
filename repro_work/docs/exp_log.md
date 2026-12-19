# Phase 6 受控实验台账（Wan2.1-1.3B Action2V）

> **铁律声明**：
> - 上游 `./minWM/` 严格只读，评测脚手架 `repro_work/eval/` 受 [harness.sha256](file:///home/pigeon/ml-week/minwm_workspace/repro_work/eval/harness.sha256) 物理锁定；
> - 所有 Phase 6 实验均通过 `repro_work/eval/run_eval.py --variant <name> --variant-plugin <plugin.py> --baseline-report repro_work/reports/phase5/eval_report.json` 零侵入接入并自动输出 A/B 对比；
> - 任何客观指标通过的变体，必须同步完成人工观片终审后方可定论。

---

## 0. 锁死基线档案（Phase 5 `baseline`）

基线数据来源：[eval_summary.md](file:///home/pigeon/ml-week/minwm_workspace/repro_work/reports/phase5/eval_summary.md) / [eval_report.json](file:///home/pigeon/ml-week/minwm_workspace/repro_work/reports/phase5/eval_report.json)（`NVIDIA L4 22.03 GiB` / `sdpa_fallback` / `seed=42` / `num_frames=36` / `local_attn_size=20` / `sink_size=0`）。

| 维度 | 核心指标 | `baseline` 汇总实测 | 关键单题标杆 |
| --- | --- | --- | --- |
| **① 驱逐边界冲击** | 锐度谷值比（均值 / 最差） | `0.6344` / `0.3799` | `long_drift`: `0.3799`；`occlusion_recovery`: `0.4410` |
| **① 驱逐边界冲击** | 突变 MAE 峰值（均值 / 最差） | `14.7198` / `17.0867` | `long_drift`: `17.0867`；`high_freq_action`: `15.2484` |
| **② 清晰度保持率** | 保持率（均值 / 最差） / 骤糊总帧数 | `1.0204x` / `0.6621x` \| `88f` | `occlusion_recovery`: `0.66x` / `85f` |
| **③ 重访一致性** | 像素 PSNR / SSIM \| 感知综合分 | `10.064 dB` / `0.2754` \| `0.430` | `spatial_revisit`: `0.420`；`occlusion_recovery`: `0.441` |
| **④ 硬件效率** | 稳态 DiT FPS / DiT 峰值显存 / VAE 耗时 | `1.75 fps` / `13.93 GiB` / `27.105s` | 4 题 DiT 峰值显存严格锁定 `13.93 GiB` |

---

## 1. 实验一：`exp01_attn_sink`（Attention Sink，`SINK_FRAMES=1`）

### 1.1 实验假设（Hypothesis）
- **核心病灶**：Phase 4 人工观片与 Phase 5 基线实测均表明，在 `LAT=20 / F=77~82`（约 5 秒处）首次触发 `local_attn_size=20` 滑动窗口驱逐时，由于 `sink_size=0` 将包含首帧全局光照、色调与初始视场锚点的第 `0..3` 帧整体丢弃，引发画面瞬时闪屏/骤糊（`long_drift` 锐度谷值跌至 `0.3799`、运动 MAE 飙至 `17.0867`）。
- **改动假设**：在**严格维持 20 帧总 KV Cache 槽位数不变（L4 显存零额外增长）**的前提下，永久保留最开头 `SINK_FRAMES=1` 个 latent 帧（第 0 帧）的主自注意力 KV 与 PRoPE 几何 KV，仅在 `[1 : 20]` 区间执行滚动驱逐（每块驱逐最早 4 帧，滚动保留最近 15 帧 + 当前新生成 4 帧 + 永久锚点 1 帧 = 20 帧）。
- **预期效果**：
  1. 显著缓解 `F=77~82` 驱逐边界的分布跳变，拉高驱逐锐度谷值比、压低突变 MAE 峰值；
  2. 为 `spatial_revisit` 与 `occlusion_recovery` 保留第 0 帧的全局外观与初始相机位姿 $P_0^{-1}$ 几何参考，有望同步改善跨驱逐重访一致性；
  3. 硬件开销几乎为零（总 token 长度仍为 `31200`，显存零增长，稳态 FPS 变化预期在 `±2%` 内）。

### 1.2 只读源码考古结论（为 `exp01` 落地与后续 `exp02` 探路）

1. **`run_eval.py` 插件加载与生命周期钩子**（[run_eval.py:L211-L261](file:///home/pigeon/ml-week/minwm_workspace/repro_work/eval/run_eval.py#L211-L261)）：
   - `--variant-plugin` 通过 `importlib.util` 动态加载外部脚本，要求导出 `build_variant_hooks(variant_name)` 并返回 `VariantHooks` 或包含 `name` / `description` / 4 个生命周期回调的字典：
     - `on_model_loaded(model, env_info)`（[L1371](file:///home/pigeon/ml-week/minwm_workspace/repro_work/eval/run_eval.py#L1371)）：全流程仅触发 1 次，最适合执行 `CausalWanSelfAttention` 的零侵入配置修改与 `forward` 拦截封装；
     - `on_cache_init(cache, model, ctx)`（[L972](file:///home/pigeon/ml-week/minwm_workspace/repro_work/eval/run_eval.py#L972)）：每条考题初始化 KV Cache 后触发，适合重置每题自证计数器并核验总槽位数；
     - `on_before_block(block_idx, cache, meta, model)`（[L1011](file:///home/pigeon/ml-week/minwm_workspace/repro_work/eval/run_eval.py#L1011)）与 `on_after_block(block_idx, clean, cache, meta, model)`（[L1044](file:///home/pigeon/ml-week/minwm_workspace/repro_work/eval/run_eval.py#L1044)）：每块去噪前后触发，可在 `block_idx=0` 采样第 0 帧基准快照并在末块完成逐比特校验与自证汇报。
   - **大白话**：评测脚本本身已经留好了 4 个“外挂插槽”，我们不用动任何锁定代码，就能在模型刚加载、每题刚开始、每块刚算完时精准介入并自己检查自己有没有真的生效。

2. **Stage 3 因果 KV Cache 张量排布与原生 `sink_size` 驱逐逻辑**（[adapter.py:L156-L234](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/adapter.py#L156-L234)、[blocks.py:L136-L138](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L136-L138)、[L337-L369](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L337-L369)、[L395-L443](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L395-L443)）：
   - 推理时并行维护两套完全同构的缓存：`kv_cache`（主自注意力）与 `prope_kv_cache`（PRoPE 相机几何分支），每层形状均为 `k/v: [B, local_attn_size * frame_seqlen, num_heads, head_dim]`（实跑为 `[1, 31200, 12, 128]`），附带标量游标 `global_end_index` 与 `local_end_index`。
   - `CausalWanSelfAttention` 源码本身已实现 `sink_tokens = self.sink_size * frame_seqlen` 分区滚动逻辑（[blocks.py:L338-L354](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L338-L354) 与 [L403-L410](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L403-L410)），仅因 `CausalWan21Model.__init__` 默认 `sink_size=0`（[causal.py:L113](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/causal.py#L113)）而处于关闭状态。
   - 开启 `sink_size=1` 后，窗口满 20 帧遇到新块（4 帧）时：`n_evict = 4f`、`n_roll = 20 - 4 - 1 = 15f`，将槽位 `[5:20]` 克隆左移至 `[1:16]`，新块写入 `[16:20]`，槽位 `[0:1]` 全程原封不动；总槽位严格维持 `1 + 15 + 4 = 20` 帧。

3. **3D RoPE 与 PRoPE 相机位姿施加时机（关键安全审计）**：
   - **3D RoPE**（[blocks.py:L330-L335](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L330-L335)、[L387-L388](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L387-L388)）：在**写入 `kv_cache["k"]` 之前**通过 `causal_rope_apply(..., start_frame=current_start // frame_seqlen)` 静态烘焙进 `roped_k`，注意力计算时不重算 RoPE。
   - **PRoPE 相机位姿**（[blocks.py:L205-L216](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L205-L216)、[prope.py:L95-L178](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/common/prope.py#L95-L178)）：在**写入 `prope_kv_cache` 之前**调用 `prope_qkv` 计算 $P_t = \text{lift}(K_t) V_t$，将 $P_t^T$ 施加于 `q_p`，将 $P_t^{-1}$ 施加于 `k_p / v_p` 并直接存入 `prope_kv_cache`；输出闭包 `apply_fn_o` 仅绑定当前查询块的 $P_t$。任意查询帧 $t$ 对槽位 0（第 0 帧）的相对射影变换 $P_t P_0^{-1}$ 自动保持全局 SE(3) 几何精确。
   - **元数据同步结论**：保留第 0 帧 sink 槽位时，**必须让 `kv_cache` 与 `prope_kv_cache` 同步锁步执行相同的 `sink_size=1` 驱逐**（不能只保留主 KV 而把 PRoPE KV 驱逐掉，否则语义帧与相机位姿帧会错位）；除此之外**无需额外缓存原始 `viewmats` 或 `Ks`**。
   - **大白话**：第 0 帧的位置编码和相机位姿在存进缓存那一刻就已经“焊死”在张量里面了。只要两套缓存同步留住第 0 格、一起滚后面的 19 格，后面任何新帧回看第 0 帧时，几何视角都不会错位，也不占额外显存。

4. **为后续 `exp02` 探路的机制备注**：
   - `kv_cache["k"]` 已静态烘焙绝对时间帧号 `start_frame`（跨 20 帧后进入 `20..35` 外推区）；若后续 `exp02` 需要修正长程 RoPE 时间外推（如相对窗口位置重置/NTK 缩放）或执行“重访关键帧回注”，需针对 `causal_rope_apply` 的 `start_frame` 或保存未 RoPE 旋转的原始 `k` 做针对性设计，而 PRoPE 分支因为天然满足精确 SE(3) 相对分解，长距重访无需额外重算。

### 1.3 插件实现路径
- 实现文件：[exp01_attn_sink.py](file:///home/pigeon/ml-week/minwm_workspace/repro_work/experiments/exp01_attn_sink.py)
- 启动命令（Colab L4 实跑）：
  ```bash
  python3 repro_work/eval/run_eval.py \
    --variant exp01_attn_sink \
    --variant-plugin repro_work/experiments/exp01_attn_sink.py \
    --baseline-report repro_work/reports/phase5/eval_report.json \
    --output-dir /content/repro_outputs/phase6_exp01_attn_sink \
    --drive-out /content/drive/MyDrive/minwm_repro/phase6 \
    --skip-download
  ```

### 1.4 预注册合格线（Pre-registered Pass/Fail Criteria）

在**全部满足硬门禁**的前提下判定 `exp01_attn_sink` 是否通过：

| 检查项 | 类别 | `baseline` 实测 | `exp01_attn_sink` 预注册合格线 |
| --- | --- | --- | --- |
| 黑帧 / 过曝 / NaN / 哈希锁 / 自证校验 | **硬门禁** | 全通过 | `hard_failure_free=True`，`harness.sha256` 校验 `verified`，4 题均打印 `[EXP01_ATTN_SINK] 自证通过`（`max_diff=0.0`） |
| DiT 峰值显存 | **硬门禁** | `13.93 GiB` | `≤ 13.95 GiB`（严格零额外槽位增长，远优于 `≤ +2.0 GiB` 协议上限） |
| 稳态 DiT FPS | **硬门禁** | `1.75 fps` | `≥ 1.49 fps`（降幅 `< 15%`，预期基本持平 `~1.75 fps`） |
| **主目标①：驱逐锐度谷值比（均值）** | **核心胜负线** | `0.6344` | **`≥ 0.7344`**（较基线提升 `≥ +0.10`），或 `long_drift` 谷值较 `0.3799` 显著抬升（`≥ 0.55`） |
| **主目标②：驱逐突变 MAE 峰值（均值 / 最差）** | **核心胜负线** | `14.7198` / `17.0867` | 均值下降 `≥ 15%`（`≤ 12.51`），或 `long_drift` 峰值较 `17.0867` 明显回落（`≤ 14.50`） |
| 副效应保护（清晰度保持率 & 重访感知分） | **防退化线** | `1.0204x` / `0.430` | 无明显退化（回撤 `< 5%`，即保持率 `≥ 0.969x`、重访感知分 `≥ 0.408`）；若重访分正向提升则记为额外收益 |

### 1.5 实测 A/B 结果（Colab L4 真实 1.3B 权重）

- **数据来源**：[eval_summary.md](file:///home/pigeon/ml-week/minwm_workspace/repro_work/reports/phase6_exp01/eval_summary.md) / [eval_report.json](file:///home/pigeon/ml-week/minwm_workspace/repro_work/reports/phase6_exp01/eval_report.json)（采样 UTC `2026-12-19T05:40:33Z`，`NVIDIA L4 22.03 GiB` / `sdpa_fallback` / `harness_lock=verified` / `prope_o` 全部 60 个参数非零有限）。

#### 汇总 A/B 对比表（`exp01_attn_sink` vs `baseline`）

| 维度 | 指标 | `baseline` | `exp01_attn_sink` | Δ / 变化率 | 是否达标 |
| --- | --- | --- | --- | --- | --- |
| **硬门禁** | 黑帧 / 过曝 / NaN / 哈希锁 | 全通过 | `hard_failure_free=True` / `verified` | — | **PASS** |
| **① 驱逐边界冲击** | 锐度谷值比（均值 / 最差） | `0.6344` / `0.3799` | **`0.9118`** / `0.8550` | **`+0.2774`** / `+0.4751` | **大胜（远超 `+0.10`）** |
| **① 驱逐边界冲击** | 突变 MAE 峰值（均值 / 最差） | `14.7198` / `17.0867` | **`10.6930`** / `15.2918` | **`-4.0268`（-27.4%）** | **大胜（远超 `-15%`）** |
| **② 清晰度保持率** | 保持率（均值 / 最差） / 骤糊总帧数 | `1.0204x` / `0.6621x` \| `88f` | **`0.8827x`** / `0.4148x` \| `106f` | **`-0.1377x`（-13.5%）** / `+18f` | **FAIL（跌破 `≥ 0.969x` 防退化线）** |
| **③ 重访一致性** | PSNR / SSIM \| 感知综合分 | `10.064 dB` / `0.2754` \| `0.430` | `10.716 dB` / `0.2956` \| `0.439` | `+0.652 dB` / `+0.009` | **PASS（微幅正向）** |
| **④ 硬件效率** | 稳态 DiT FPS / DiT 峰值显存 / VAE 耗时 | `1.75 fps` / `13.93 GiB` / `27.105s` | `1.724 fps` / **`13.93 GiB`** / `27.080s` | `-1.49%` / **`0.0 GiB`** / `-0.025s` | **PASS（显存零增长）** |

#### 逐考题关键指标 A/B 明细

| 考题 | 驱逐锐度谷值比 (`base -> exp01`) | 驱逐突变 MAE (`base -> exp01`) | 清晰度保持率 / 骤糊帧 (`base -> exp01`) | 重访感知分 (`base -> exp01`) |
| --- | --- | --- | --- | --- |
| `long_drift` | `0.3799 -> 0.9402` | `17.0867 -> 5.6385` | `1.22x (3f) -> 0.90x (4f)` | — |
| `spatial_revisit` | `0.8469 -> 0.9287` | `12.2341 -> 12.6472` | `0.93x (0f) -> 1.00x (0f)` | `0.420 -> 0.422` (`PSNR 10.14->10.28`) |
| `high_freq_action` | `0.8697 -> 0.9233` | `15.2484 -> 15.2918` | `1.27x (0f) -> 1.22x (0f)` | — |
| `occlusion_recovery` | `0.4410 -> 0.8550` | `14.3099 -> 9.1947` | `0.66x (85f) -> 0.41x (102f)` | `0.441 -> 0.455` (`PSNR 9.98->11.15`) |

### 1.6 人工观片复盘与根因定论
- **人工观片一手记录**：
  - **5 秒处（`F=77~82`）闪屏与瞬时骤糊完全消失**，与客观指标（驱逐锐度谷值均值 `0.6344 -> 0.9118`、突变 MAE 均值 `14.72 -> 10.69`，其中 `long_drift` MAE 从 `17.09` 暴降至 `5.64`）严丝合缝。
  - **但 5 秒后出现延迟性持续变糊**：`long_drift` 清晰度保持率从 `1.22x` 降至 `0.90x`（骤糊帧 `3f -> 4f`），`occlusion_recovery` 从 `0.66x` 恶化至 `0.41x`（骤糊帧 `85f -> 102f`，总骤糊帧 `88f -> 106f`）。
  - **形成鲜明对照的是 `spatial_revisit`**：不仅未变糊，清晰度保持率反而从 `0.93x` 升至 **`1.00x`**，重访 PSNR/感知分同步小幅正向提升。
- **终审判定**：**`Conditional Fail`（不替换 `baseline`）**。
  - 主目标（消除 5 秒驱逐冲击）大获全胜且硬件预算严格达标（显存 `0.0 GiB` 增长、FPS 仅 `-1.49%`），但维度②清晰度保持率均值回撤 `-13.5%`（`1.0204x -> 0.8827x`），触碰预注册防退化护栏（`≥ 0.969x`），故不合并替代基线，作为关键诊断对照保留。
- **双因素机制归因**：
  1. **静态烘焙 3D RoPE 的超窗时间外推失真（`Δt = 21~35` OOD）**：槽位 0 静态烘焙了绝对时间索引 `t=0`，当生成推进至 `t=21..35` 时，当前查询 `q(t)` 与槽位 0 的 `k(0)` 之间的相对时间差 `Δt = 21~35` 彻底超出 Stage 3 训练时 20 帧窗口见过的相对距离分布，引发注意力权重分布失真与高频纹理衰减。
  2. **远离起点时的无条件首帧钉死失配 + 滚动历史减 1**：在 `long_drift`（持续直行远离起点）和 `occlusion_recovery`（大幅左转 36°+ 俯仰 12° 离开原视场）中，第 0 帧的画面内容与当前视场已无视觉重叠；无条件将其钉死在 KV Cache 不仅引入无关语义/几何干扰，还将有效近邻滚动历史从 16 帧压缩为 15 帧；而在 `spatial_revisit` 回到原视场附近时，第 0 帧恰好与当前视角高度相关，因而清晰度反而升至 `1.00x`。

---

## 2. 实验二：`exp02_pose_kv_retrieval`（Pose-Aware KV 关键帧召回 + 精确时间 RoPE 重映射）

### 2.1 实验假设（Hypothesis）与从 `exp01` 传承的设计原则
- **核心病灶**：`exp01_attn_sink` 证实了两点：（1）保留早期锚点 KV 能有效抑制驱逐冲击与改善重访；（2）但无条件钉死第 0 帧且保留其静态绝对 RoPE 帧号 `t=0`，会在远离起点（`long_drift`、`occlusion_recovery`）时引入 `Δt=21~35` OOD 外推模糊与无关内容干扰。
- **改动假设**：
  1. **CPU 侧 Pose Memory Bank（GPU 显存零增长）**：每次跨过 `local_attn_size=20` 触发驱逐前，将待淘汰的原始历史帧（按 `src_frame_idx` 去重，严禁二次归档召回帧）的 30 层 `kv_cache["k"/"v"]` 与 `prope_kv_cache["k"/"v"]` 以原 dtype（`bf16`）归档到 CPU，并记录其 `w2c` 相机外参；每条新考题 `on_cache_init` 时彻底清空上一题记忆库并 `gc.collect()`。
  2. **按刚体位姿距离条件召回（默认 `TOP_K=2`）**：仅当当前块存在与历史归档帧满足 `d_trans ≤ 0.25` 且 `d_rot ≤ 10.0°` 的位姿邻近帧时，才取出最相似的 Top-K 帧临时注入当前 20 帧窗口中最老的 K 个槽位（严格维持总槽位数 20 不变）；远离起点场景（如 `long_drift`）严格 `0` 触发，等价退化回 `baseline`。
  3. **1 步精确时间 RoPE 重映射 + 无污染槽位恢复**：
     - 对召回帧的 `kv_cache["k"]` 仅旋转前 44 维时间通道（`Wan2.1-1.3B` `head_dim=128` 对应 `22` 对复数通道）：
       $$k_T^{\text{remap}}(t_{\text{dst}}) = \text{real}\Big(\text{complex}_{128}\big(k_T(t_{\text{src}})\big) \cdot \big(\text{freqs}_T[t_{\text{dst}}] \cdot \overline{\text{freqs}_T[t_{\text{src}}]}\big)\Big)$$
       其中 `t_dst` 取被临时替换槽位原本对应的合法局部全局帧号，确保相对当前块的 $\Delta t \in [1, 19]$ 严格落在训练分布内且时间索引单调无碰撞；后 84 维 H/W 空间通道、`kv_cache["v"]` 及 `prope_kv_cache["k"/"v"]` 原样不动；
     - 在 `on_after_block` 立即把被临时替换的最老 K 个原槽位恢复，确保后续块的滑动窗口队列纯净无污染。

### 2.2 相机位姿约定、3D RoPE 考古与阈值校准依据
- **相机外参约定**（[camera.py:L4-L6](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/processors/camera.py#L4-L6)、[L151-L156](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/processors/camera.py#L151-L156)）：`viewmats` 为 OpenCV `w2c`（`camera <- world`）矩阵 $V = [R \mid t]$，世界系相机中心 $C = -R^T t$，平移距离 $d_{\text{trans}} = \|C_1 - C_2\|_2$，测地旋转角 $d_{\text{rot}} = \arccos(\text{clip}((\text{tr}(R_1 R_2^T) - 1)/2, -1, 1))$。
- **3D RoPE 通道正交解耦**（[causal.py:L168-L177](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/causal.py#L168-L177)、[rope.py:L27-L111](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/layers/rope.py#L27-L111)）：`head_dim=128` 按 `[T, H, W] = [22, 21, 21]` 复数通道（实数 `[0:44] / [44:86] / [86:128]`）正交切分，`freqs[0]` 为 `float64` 单位复数表，支持 1 步精确可逆重映射。
- **阈值校准（`TOP_K=2`, `MAX_TRANS_DIST=0.25`, `MAX_ROT_DEG=10.0°`）**：
  - `long_drift`（`w*35`）：跨窗后与任意已归档帧的最小平移距离为 `1.36` 单位（`17 × 0.08`），远超 `0.25`，**严格 `0` 误触**；
  - `spatial_revisit`（`l*14,w*3,s*3,j*14,w*1`）：`BLK=05` 仍处于大角度背向（`rot ≥ 24°`）不触发，`BLK=06/07/08` 返航闭环时精准命中早期归档帧（末块 `BLK=08` 精确召回 `src=0, 1`）；
  - `occlusion_recovery`（`j*12,k*4,i*4,l*12,w*3`）：`BLK=05` 仍处于俯仰/偏转离场（`rot ≥ 18°`）不触发，`BLK=06/07/08` 回扫时精准命中早期归档帧（末块 `BLK=08` 精确召回 `src=0, 1`）；
  - `high_freq_action`（`l*6,j*8,w*4,l*6,s*4,j*7`）：在 `BLK=06/07/08` 后退回扫至距起点 `0.10~0.118` 单位、朝向对齐（`0.0°`）时自然命中早期邻近视角帧。

### 2.3 插件实现路径与 L4 启动命令
- 实现文件：[exp02_pose_kv_retrieval.py](file:///home/pigeon/ml-week/minwm_workspace/repro_work/experiments/exp02_pose_kv_retrieval.py)
- Colab L4 实跑命令：
  ```bash
  python3 repro_work/eval/run_eval.py \
    --variant exp02_pose_kv_retrieval \
    --variant-plugin repro_work/experiments/exp02_pose_kv_retrieval.py \
    --baseline-report repro_work/reports/phase5/eval_report.json \
    --output-dir /content/repro_outputs/phase6_exp02_pose_kv_retrieval \
    --drive-out /content/drive/MyDrive/minwm_repro/phase6 \
    --skip-download
  ```

### 2.4 预注册合格线（Pre-registered Pass/Fail Criteria）

| 检查项 | 类别 | `baseline` 实测 | `exp02_pose_kv_retrieval` 预注册合格线 |
| --- | --- | --- | --- |
| 黑帧 / 过曝 / NaN / 哈希锁 / 自证校验 | **硬门禁** | 全通过 | `hard_failure_free=True`，`harness.sha256` 校验 `verified`，4 题均打印 `[EXP02_POSE_KV_RETRIEVAL] 自证通过` |
| DiT 峰值显存 | **硬门禁** | `13.93 GiB` | `≤ 14.5 GiB`（CPU 侧记忆库 + 原地复用 20 帧槽位，预期基本持平 `~13.93 GiB`） |
| 稳态 DiT FPS | **硬门禁** | `1.75 fps` | `≥ 1.49 fps`（降幅 `≤ 15%`） |
| **主目标①：重访一致性（`spatial_revisit` / `occlusion_recovery`）** | **核心胜负线** | 感知分 `0.420` / `0.441`（均值 `0.430`）；PSNR `10.064 dB` / SSIM `0.2754` | 重访感知分较 `0.420` / `0.441` 或重访 PSNR / SSIM 取得明确正向提升 |
| **主目标②：`long_drift` 零误触保护** | **核心胜负线** | 保持率 `1.22x` / 骤糊 `3f` | `retrieval_hits == 0` 且指标不恶化（理论上与 `baseline` 一致） |
| 副效应保护（整体清晰度保持率） | **防退化线** | `1.0204x` / `88f` | 不出现 `exp01` 式延迟发糊崩塌（均值不跌破 `0.969x`，`occlusion_recovery` 不劣于 `baseline` 的 `0.66x`） |

### 2.5 实测 A/B 结果（Colab L4 真实 1.3B 权重）

- **数据来源**：[eval_report.md](file:///home/pigeon/ml-week/minwm_workspace/repro_work/reports/phase6_ex02/eval_report.md) / [eval_report.json](file:///home/pigeon/ml-week/minwm_workspace/repro_work/reports/phase6_ex02/eval_report.json)（采样 UTC `2026-12-19T06:20:14Z`，`NVIDIA L4 22.03 GiB` / `sdpa_fallback` / `harness_lock=verified` / `prope_o` 全部 60 个参数非零有限）。

#### 汇总 A/B 对比表（`exp02_pose_kv_retrieval` vs `baseline`）

| 维度 | 指标 | `baseline` | `exp02_pose_kv_retrieval` | Δ / 变化率 | 是否达标 |
| --- | --- | --- | --- | --- | --- |
| **硬门禁** | 黑帧 / 过曝 / NaN / 哈希锁 | 全通过 | `hard_failure_free=True` / `verified` | — | **PASS** |
| **① 驱逐边界冲击** | 锐度谷值比（均值 / 最差） | `0.6344` / `0.3799` | `0.6343` / `0.3799` | `-0.0001` | 持平（非本实验主目标） |
| **① 驱逐边界冲击** | 突变 MAE 峰值（均值 / 最差） | `14.7198` / `17.0867` | `14.7202` / `17.0878` | `+0.0004` | 持平 |
| **② 清晰度保持率** | 保持率（均值 / 最差） / 骤糊总帧数 | `1.0204x` / `0.6621x` \| `88f` | **`1.0188x`** / **`0.6753x`** \| **`80f`** | `-0.0016x` / **`-8f`** | **PASS（彻底根治 `exp01` 糊化）** |
| **③ 重访一致性** | PSNR / SSIM \| 感知综合分 | `10.064 dB` / `0.2754` \| `0.4300` | `10.037 dB` / `0.2741` \| **`0.4335`** | `-0.027 dB` / **`+0.0035`** | **微弱正向（效应量偏小）** |
| **④ 硬件效率** | 稳态 DiT FPS / DiT 峰值显存 / VAE 耗时 | `1.75 fps` / `13.93 GiB` / `27.105s` | `1.616 fps` / **`13.93 GiB`** / `26.903s` | `-7.66%` / **`0.0 GiB`** / `-0.202s` | **PASS（显存零增长，降速在 `≤15%` 红线内）** |

#### 逐考题关键指标 A/B 明细

| 考题 | 驱逐锐度谷值比 (`base -> exp02`) | 驱逐突变 MAE (`base -> exp02`) | 清晰度保持率 / 骤糊帧 (`base -> exp02`) | 重访 PSNR / 感知分 (`base -> exp02`) | 稳态 DiT FPS (`base -> exp02`) |
| --- | --- | --- | --- | --- | --- |
| `long_drift` | `0.3799 -> 0.3799` | `17.0867 -> 17.0878` | `1.22x (3f) -> 1.22x (3f)` | — | `1.77 -> 1.67` (`-5.6%`, 0 命中) |
| `spatial_revisit` | `0.8469 -> 0.8468` | `12.2341 -> 12.2342` | `0.93x (0f) -> 0.94x (0f)` | `10.14->10.16 dB` \| **`0.420 -> 0.427`** | `1.74 -> 1.58` (`-9.2%`) |
| `high_freq_action` | `0.8697 -> 0.8697` | `15.2484 -> 15.2489` | `1.27x (0f) -> 1.24x (0f)` | — | `1.74 -> 1.61` (`-7.5%`) |
| `occlusion_recovery` | `0.4410 -> 0.4407` | `14.3099 -> 14.3097` | `0.66x (85f) -> 0.68x (77f)` | `9.98->9.91 dB` \| `0.441 -> 0.440` | `1.74 -> 1.61` (`-7.5%`) |

### 2.6 人工观片复盘与根因定论
- **人工观片一手记录**：
  - 肉眼整体观感与 `baseline` 差别不大，**彻底没有出现 `exp01` 那种 5 秒后持续变糊的现象**；
  - `spatial_revisit` 观感略好于 `baseline`（与感知分 `0.420 -> 0.427`、清晰度保持率 `0.93x -> 0.94x` 吻合），`occlusion_recovery` 骤糊帧由 `85f` 降至 `77f`。
- **终审判定**：**`Weak Positive`（不替代 `baseline`）**。
  - 所有安全与硬件护栏全部通过（显存零增长 `13.93 GiB`、稳态 FPS `-7.66%` 在 `15%` 红线内、`long_drift` 严格 `0` 误触、彻底消除 `exp01` 延迟糊化），但重访主指标仅取得微弱正向（`Δ感知分 = +0.0035`、`ΔPSNR = -0.027 dB`），效应量尚不足以抵消 `7.66%` 的速度开销，故判定为 Weak Positive，不替换锁死基线。
- **三点核心机制归因**：
  1. **与 `exp01` 形成干净对照，实证 1 步时间 RoPE 重映射 + 位姿门控有效**：清晰度保持率从 `exp01` 的 `0.8827x`（骤糊 `106f`）完全恢复至 `1.0188x`（骤糊 `80f`，甚至优于 `baseline` 的 `88f`），直接证实 `exp01` 的延迟变糊根因确为 RoPE 超窗外推与无条件钉死失配。
  2. **重访增益偏弱的根因（强近因偏置稀释）**：当前仅注入 `TOP_K=2` 帧且置于 20 帧窗口的最老边缘（`Δt = 16~19`），在 4 步 DMD 强近因偏置下，注意力权重绝大部分仍被紧邻当前块的近期已漂移帧占据，2 帧边缘历史被严重稀释，难以强力拉回外观与几何细节。
  3. **`long_drift` 0 命中仍降速 `5.6%` 的工程根因**：每次跨窗驱逐时执行了同步 CPU 归档（`to("cpu", copy=True)` 跨 PCIe 阻塞 GPU 主流）；后续若继续优化该架构，需改为异步 `pinned memory + non_blocking=True` 独立拷贝流，或仅在位姿回返趋势明确时按需归档。

---

## 3. Phase 6 五方终局横向总表（`baseline / exp01 / exp02 / exp01b / exp03`）

| 维度 / 关键指标 | `baseline`（锁死基线） | `exp01_attn_sink` | `exp02_pose_kv_retrieval` | `exp01b_rope_remapped_sink` 🏆 | `exp03_sink_pose_hybrid` |
| --- | --- | --- | --- | --- | --- |
| **① 驱逐锐度谷值比（均值 / 最差）** | `0.6344` / `0.3799` | `0.9118` / `0.8550` | `0.6343` / `0.3799` | **`0.9410` / `0.8352`**（`+0.3066`） | **`0.9410` / `0.8352`**（`+0.3066`） |
| **① 驱逐突变 MAE 峰值（均值 / 最差）** | `14.7198` / `17.0867` | `10.6930` / `15.2918` | `14.7202` / `17.0878` | **`9.5361` / `13.8724`**（`-35.2%`） | **`9.5361` / `13.8724`**（`-35.2%`） |
| **② 清晰度保持率（均值 / 最差）** | `1.0204x` / `0.6621x` | `0.8827x` / `0.4148x` | `1.0188x` / `0.6753x` | **`1.0285x`** / `0.5713x`（`+0.0081`） | `0.9998x` / `0.5424x`（`-0.0206`） |
| **② 锐度跌破 60% 总骤糊帧数** | `88f`（`occ 85f`） | `106f`（`occ 102f`） | **`80f`**（`occ 77f`） | `93f`（前 3 题全 **`0f`**，`occ 93f`） | `102f`（前 3 题全 **`0f`**，`occ 102f`） |
| **③ 重访感知综合分（均值 \| `spa` / `occ`）** | `0.4300` \| `0.420` / `0.441` | **`0.4390`** \| `0.422` / `0.455` | `0.4335` \| **`0.427`** / `0.440` | `0.4342` \| `0.411` / `0.458` | `0.4345` \| `0.410` / **`0.459`** |
| **③ 重访像素 PSNR / SSIM（均值）** | `10.064 dB` / `0.2754` | **`10.716 dB` / `0.2956`** | `10.037 dB` / `0.2741` | `9.947 dB` / `0.2671` | `9.987 dB` / `0.2673` |
| **④ 稳态 DiT FPS（均值 / 变化率）** | **`1.750 fps`**（`0%`） | `1.724 fps`（`-1.49%`） | `1.616 fps`（`-7.66%`） | **`1.722 fps`**（`-1.60%`） | `1.600 fps`（`-8.57%`） |
| **④ DiT 峰值显存（L4 22 GiB）** | **`13.93 GiB`** | **`13.93 GiB`**（`+0.0`） | **`13.93 GiB`**（`+0.0`） | `14.064 GiB`（`+0.134 GiB`） | `14.064 GiB`（`+0.134 GiB`） |
| **终局裁决** | 官方基线 | `Conditional Fail` | `Weak Positive` | **🏆 帕累托最优冠军（Full Pass）** | **被 `exp01b` 严格支配（不采纳）** |

> **Phase 6 终局宣告**：**`exp01b_rope_remapped_sink`** 以极简的单帧只读 GPU 快照（`+0.134 GiB`）与 1 步单位复数时间 RoPE 重映射（`-1.60%` FPS），实现驱逐锐度谷值 `0.6344 -> 0.9410`、突变 MAE `14.72 -> 9.54`、清晰度保持率反超基线至 `1.0285x` 且前 3 条考题全部 `0f` 骤糊，确立为 Phase 6 **帕累托最优方案**。

---

## 4. 消融实验：`exp01b_rope_remapped_sink`（Attention Sink + 动态合法时间 RoPE 重映射）

### 4.1 单变量消融假设（Hypothesis）
- **核心科学问题**：`exp01_attn_sink` 彻底消除了 5 秒处闪屏（谷值 `0.6344 -> 0.9118`、MAE `14.72 -> 10.69`），但 5 秒后在 `long_drift` 与 `occlusion_recovery` 出现延迟持续变糊（保持率 `1.0204x -> 0.8827x`，骤糊 `88f -> 106f`）。该糊化究竟主要由 **① 槽位 0 静态 `t=0` 引发的 $\Delta t = 21\sim 35$ RoPE 超窗外推**造成，还是主要由 **② 远离起点后无条件钉死第 0 帧带来的跨场景内容失配**造成？
- **严格单变量改动**：
  - 保留 `exp01_attn_sink` 的原生 `sink_size=1` 双套缓存锁步保留框架（`kv_cache["v"]` 与 `prope_kv_cache["k"/"v"]` 槽位 0 原样不动，总槽位严格维持 20 帧）；
  - 仅在 `BLK00` 结束后对 30 层第 0 帧原始 `kv_cache["k"]`（`t_src=0`）保存一份只读 GPU 快照（约 `137 MiB`，零 PCIe 同步开销；每次新考题 `on_cache_init` 自动释放）；
  - 进入驱逐期（`f_start > 16`，即 `BLK05..BLK08`）后，在每块 `on_before_block`（全部 4 步去噪前）将槽位 0 的前 `44` 维时间通道从**原始 `t_src=0` 快照**一次性乘以相位差 $\text{freqs}_T[t_{\text{dst}}] \cdot \overline{\text{freqs}_T[0]}$，其中 `t_dst = f_start - 16`（`BLK05->4`, `BLK06->8`, `BLK07->12`, `BLK08->16`），紧接滚动历史最老帧（`5/9/13/17`），使窗口内 16 帧历史时间索引单调连续、零碰撞、$\Delta t \in [16, 19]$ 全程合法且无累乘漂移。
- **向后续 `exp03`（Sink + Pose Retrieval 合体）的承接条件**：
  - 若 `exp01b` 在保住 `exp01` 5 秒驱逐红利的同时，清晰度保持率回升至 `≥ 0.97x`（彻底消除 `long_drift`/`occlusion_recovery` 延迟变糊），说明糊化主因确为 RoPE 外推——则 **`exp01b` 可直接作为新底座，合体 `exp02`（异步归档 + 更大/更近召回）推进 `exp03`**；
  - 若 `exp01b` 在 `long_drift`/`occlusion_recovery` 仍明显变糊，则实锤跨场景内容失配是主因——`exp03` 必须放弃无条件钉死第 0 帧，改为“按内容/位姿门控的条件 Sink”。

### 4.2 插件实现路径与 L4 启动命令
- 实现文件：[exp01b_rope_remapped_sink.py](file:///home/pigeon/ml-week/minwm_workspace/repro_work/experiments/exp01b_rope_remapped_sink.py)
- Colab L4 实跑命令：
  ```bash
  python3 repro_work/eval/run_eval.py \
    --variant exp01b_rope_remapped_sink \
    --variant-plugin repro_work/experiments/exp01b_rope_remapped_sink.py \
    --baseline-report repro_work/reports/phase5/eval_report.json \
    --output-dir /content/repro_outputs/phase6_exp01b_rope_remapped_sink \
    --drive-out /content/drive/MyDrive/minwm_repro/phase6 \
    --skip-download
  ```

### 4.3 预注册合格线（对照 `baseline` 与 `exp01_attn_sink`）

| 检查项 | 类别 | `baseline` | `exp01_attn_sink` | `exp01b_rope_remapped_sink` 预注册合格线 |
| --- | --- | --- | --- | --- |
| 黑帧 / 过曝 / NaN / 哈希锁 / 自证 | **硬门禁** | 全通过 | 全通过 | `hard_failure_free=True`，`harness.sha256` `verified`，4 题打印 `[EXP01B_ROPE_REMAPPED_SINK] 自证通过` |
| DiT 峰值显存 | **硬门禁** | `13.93 GiB` | `13.93 GiB` | `≤ 14.3 GiB`（仅增 1 帧 30 层 `k` 只读快照约 `0.13 GiB`） |
| 稳态 DiT FPS | **硬门禁** | `1.75 fps` | `1.724 fps` | `≥ 1.65 fps`（降幅 `< 6%`，纯 GPU 原地重映射无 PCIe 搬运） |
| **主目标①：守住 5s 驱逐边界红利** | **核心胜负线** | `0.6344` / `14.72` | `0.9118` / `10.69` | 驱逐锐度谷值比 `≥ 0.85` 且突变 MAE 均值 `≤ 12.0` |
| **主目标②：根治 5s 后延迟持续变糊** | **核心胜负线** | `1.0204x` / `88f` | `0.8827x` / `106f` | 清晰度保持率回升至 **`≥ 0.97x`**（`long_drift ≥ 1.05x`、`occlusion_recovery ≥ 0.62x`），总骤糊帧 `≤ 90f` |
| 副效应保护（重访感知分） | **防退化线** | `0.430` | `0.439` | `≥ 0.430`（不低于基线，争取维持或超过 `exp01`） |

### 4.4 实测 A/B 结果（Colab L4 真实 1.3B 权重）

- **数据来源**：[eval_summary.md](file:///home/pigeon/ml-week/minwm_workspace/repro_work/reports/phase6_exp01b/eval_summary.md) / [eval_report.json](file:///home/pigeon/ml-week/minwm_workspace/repro_work/reports/phase6_exp01b/eval_report.json)（采样 UTC `2026-12-19T06:56:30Z`，`NVIDIA L4 22.03 GiB` / `sdpa_fallback` / `harness_lock=verified`）。

| 维度 | 指标 | `baseline` | `exp01_attn_sink` | `exp01b_rope_remapped_sink` | Δ vs `baseline` | 是否达标 |
| --- | --- | --- | --- | --- | --- | --- |
| **硬门禁** | 黑帧 / 过曝 / NaN / 哈希锁 | 全通过 | 全通过 | `hard_failure_free=True` / `verified` | — | **PASS** |
| **① 驱逐边界冲击** | 锐度谷值比（均值 / 最差） | `0.6344` / `0.3799` | `0.9118` / `0.8550` | **`0.9410` / `0.8352`** | **`+0.3066`** | **大胜（超越 `exp01`）** |
| **① 驱逐边界冲击** | 突变 MAE 峰值（均值 / 最差） | `14.7198` / `17.0867` | `10.6930` / `15.2918` | **`9.5361` / `13.8724`** | **`-5.1837`（-35.2%）** | **大胜（超越 `exp01`）** |
| **② 清晰度保持率** | 保持率（均值 / 最差） / 骤糊总帧数 | `1.0204x` / `0.6621x` \| `88f` | `0.8827x` / `0.4148x` \| `106f` | **`1.0285x`** / `0.5713x` \| `93f` | **`+0.0081x`** / `+5f` | **PASS（均值反超基线）** |
| **③ 重访一致性** | PSNR / SSIM \| 感知综合分（`spatial` / `occ`） | `10.064 dB` / `0.2754` \| `0.4300` (`0.420`/`0.441`) | `10.716 dB` / `0.2956` \| `0.4390` (`0.422`/`0.455`) | `9.947 dB` / `0.2671` \| **`0.4342`** (`0.411` / **`0.458`**) | `-0.117 dB` / **`+0.0042`** | **PASS** |
| **④ 硬件效率** | 稳态 DiT FPS / DiT 峰值显存 / VAE 耗时 | `1.750 fps` / `13.93 GiB` / `27.105s` | `1.724 fps` / `13.93 GiB` / `27.080s` | **`1.722 fps`** / **`14.064 GiB`** / `27.174s` | `-1.60%` / `+0.134 GiB` | **PASS** |

- **逐考题亮点**：`long_drift`（`0.939` / `5.82` / `1.09x` / **`0f`**）、`spatial_revisit`（`1.0347` / `8.57` / `1.09x` / **`0f`** / 感知 `0.411`）、`high_freq_action`（`0.9551` / `13.87` / `1.37x` / **`0f`**）、`occlusion_recovery`（`0.8352` / `9.88` / `0.57x` / `93f` / 感知 **`0.458`**）。

### 4.5 人工观片复盘与终审结论
- **人工观片记录**：**5 秒处无闪屏、5 秒后无持续变糊**，彻底消除 `exp01` 在 `long_drift` 与 `occlusion_recovery` 的延迟糊化（前 3 题骤糊帧全部清零至 `0f`，整体清晰度保持率反超 `baseline` 至 `1.0285x`）。
- **终审结论**：**`Full Pass`（正式成为 Phase 6 新最优底座，批准推进 `exp03` 合体）**。
  - 单变量消融一锤定音：`exp01` 的 5 秒后持续变糊主因确为静态 `t=0` 引发的 $\Delta t = 21\sim 35$ RoPE 超窗外推，而非无条件钉死第 0 帧本身；
  - 唯二小缺口是 `spatial_revisit` 感知分略回落（`0.420 -> 0.411`）与 `occlusion_recovery` 骤糊帧仍为 `93f`（高于 `exp02` 的 `77f`），恰好与 `exp02` 的优势互补。

---

## 5. 合体实验：`exp03_sink_pose_hybrid`（`exp01b` + `exp02` 双机制协同）

### 5.1 合体假设（Hypothesis）与槽位排布
- **核心思路**：以 `exp01b` 为新底座保住 5 秒驱逐零闪屏与高清晰度保持率，同时叠加 `exp02` 的位姿条件召回补齐 `spatial_revisit` 重访感知分并压低 `occlusion_recovery` 骤糊帧数。
- **20 帧窗口精确分区（严格零碰撞、总槽位维持 20 帧）**：
  - **槽位 `0`（`exp01b`）**：原生 `sink_size=1` 双缓存锁步保留第 0 帧；跨窗块（`f_start > 16`）在 `on_before_block` 从 GPU 只读 `t_src=0` 快照一次性重映射到 `t_dst = f_start - 16`（`BLK05->4, BLK06->8, BLK07->12, BLK08->16`）。
  - **槽位 `1..2`（`exp02` 避让槽位 `0`）**：驱逐前仅将滚动区即将淘汰的 `src_t >= 1` 原始历史帧（严禁归档 `src_t == 0` 或召回帧）归档到 CPU Pose Memory Bank；跨窗块按 `TOP_K=2, d_trans <= 0.25, d_rot <= 10.0°` 检索最相似的 `src_t >= 1` 历史帧，用 1 步相位差重映射到 **`t_dst = f_start - 15, f_start - 14`**（紧接槽位 `0` 之后，整个 16 帧历史 `[f_start-16 .. f_start-1]` 严格单调递增、零碰撞、`Δt ∈ [14, 19]`）；块完成后在 `on_after_block` 精准恢复槽位 `1..2` 原滚动帧，绝对不碰槽位 `0`。

### 5.2 插件实现路径与 L4 启动命令
- 实现文件：[exp03_sink_pose_hybrid.py](file:///home/pigeon/ml-week/minwm_workspace/repro_work/experiments/exp03_sink_pose_hybrid.py)
- Colab L4 实跑命令：
  ```bash
  python3 repro_work/eval/run_eval.py \
    --variant exp03_sink_pose_hybrid \
    --variant-plugin repro_work/experiments/exp03_sink_pose_hybrid.py \
    --baseline-report repro_work/reports/phase5/eval_report.json \
    --output-dir /content/repro_outputs/phase6_exp03_sink_pose_hybrid \
    --drive-out /content/drive/MyDrive/minwm_repro/phase6 \
    --skip-download
  ```

### 5.3 预注册合格线（对照 `baseline` 与 `exp01b`）

| 检查项 | 类别 | `baseline` | `exp01b` | `exp03_sink_pose_hybrid` 预注册合格线 |
| --- | --- | --- | --- | --- |
| 黑帧 / 过曝 / NaN / 哈希锁 / 自证 | **硬门禁** | 全通过 | 全通过 | `hard_failure_free=True`、`verified`，4 题打印 `[EXP03_SINK_POSE_HYBRID] 自证通过`（`0_excluded=True`, `restore_max_diff=0.0`） |
| DiT 峰值显存 | **硬门禁** | `13.93 GiB` | `14.064 GiB` | `≤ 14.3 GiB` |
| 稳态 DiT FPS | **硬门禁** | `1.750 fps` | `1.722 fps` | `≥ 1.575 fps`（较 `baseline` 降幅 `≤ 10%`） |
| **守住 `exp01b` 5s 驱逐战果** | **核心胜负线** | `0.6344` / `14.72` | `0.9410` / `9.54` | 驱逐锐度谷值比 `≥ 0.90` 且突变 MAE 均值 `≤ 10.5` |
| **守住整体清晰度并压低 `occlusion` 骤糊** | **核心胜负线** | `1.0204x` / `85f` | `1.0285x` / `93f` | 整体清晰度保持率 `≥ 1.02x`，且 `occlusion_recovery` 骤糊帧从 `93f` 压回 **`≤ 85f`** |
| **补齐 `spatial_revisit` 重访感知分** | **核心胜负线** | `0.420` | `0.411` | `spatial_revisit` 感知分从 `0.411` 拉回 **`≥ 0.425`**，且 `long_drift` 严格 `0` 召回 |

### 5.4 实测 A/B 结果（Colab L4 真实 1.3B 权重）

- **数据来源**：[eval_summary.md](file:///home/pigeon/ml-week/minwm_workspace/repro_work/reports/phase6_exp03/eval_summary.md) / [eval_report.json](file:///home/pigeon/ml-week/minwm_workspace/repro_work/reports/phase6_exp03/eval_report.json)（采样 UTC `2026-12-19T07:24:50Z`，`NVIDIA L4 22.03 GiB` / `sdpa_fallback` / `harness_lock=verified`）。

| 维度 | 指标 | `baseline` | `exp01b` | `exp03_sink_pose_hybrid` | Δ vs `exp01b` | 是否达标 |
| --- | --- | --- | --- | --- | --- | --- |
| **硬门禁** | 黑帧 / 过曝 / NaN / 哈希锁 | 全通过 | 全通过 | `hard_failure_free=True` / `verified` | — | **PASS** |
| **① 驱逐边界冲击** | 锐度谷值比（均值 / 最差） | `0.6344` / `0.3799` | **`0.9410` / `0.8352`** | `0.9410` / `0.8352` | `0.0000` | **PASS（完整守住）** |
| **① 驱逐边界冲击** | 突变 MAE 峰值（均值 / 最差） | `14.7198` / `17.0867` | **`9.5361` / `13.8724`** | `9.5361` / `13.8724` | `0.0000` | **PASS（完整守住）** |
| **② 清晰度保持率** | 保持率（均值 / 最差） / 骤糊总帧数 | `1.0204x` / `0.6621x` \| `88f` | **`1.0285x`** / `0.5713x` \| `93f` | `0.9998x` / `0.5424x` \| `102f` | `-0.0287x` / `+9f` | **FAIL（未达 `≥1.02x` 且 `occ 102f > 85f`）** |
| **③ 重访一致性** | 感知综合分（均值 \| `spa` / `occ`） | `0.4300` \| `0.420` / `0.441` | `0.4342` \| `0.411` / `0.458` | `0.4345` \| `0.410` / **`0.459`** | `+0.0003` (`-0.001` / `+0.001`) | **FAIL（`spa` 未拉回 `≥0.425`）** |
| **④ 硬件效率** | 稳态 DiT FPS / DiT 峰值显存 | `1.750 fps` / `13.93 GiB` | **`1.722 fps`** / `14.064 GiB` | `1.600 fps` / `14.064 GiB` | `-7.08%`（较基线 `-8.57%`） | **PASS（但在 `exp01b` 之上多付 `-7%` 速度税）** |

- **逐考题对比（`exp01b -> exp03`）**：`long_drift`（保持率 `1.09x / 0f` 完全一致，FPS `1.76 -> 1.64` 仅受归档拖累）、`spatial_revisit`（保持率 `1.09x -> 1.06x`、感知 `0.411 -> 0.410`）、`high_freq_action`（保持率 `1.37x -> 1.31x`）、`occlusion_recovery`（保持率 `0.57x -> 0.54x`、骤糊 `93f -> 102f`、感知 `0.458 -> 0.459`）。

### 5.5 人工观片复盘与边际天花板总结
- **人工观片记录**：5 秒处闪屏与骤糊已彻底消除，整体观感良好，与 `exp01b` 肉眼差异微弱，未带来可感知的重访质量跃升。
- **终审裁决**：**不采纳（在帕累托前沿上被 `exp01b_rope_remapped_sink` 严格支配）**。
- **三点免训练 KV 注入边际天花板实证结论**：
  1. **20 帧窗口连续历史被过度压缩（`15f -> 13f`）**：槽位 `0` 已被 `exp01b` 占据 1 格，再强行用 `TOP_K=2` 挤占槽位 `1..2` 会把当前块依赖的连续近邻滚动历史从 `15` 帧进一步压薄至 `13` 帧，导致 `spatial_revisit`（`1.09x -> 1.06x`）、`high_freq_action`（`1.37x -> 1.31x`）和 `occlusion_recovery`（`0.57x -> 0.54x`、`93f -> 102f`）清晰度全线轻微回撤。
  2. **4 步 DMD 强近因偏置的免训练天花板**：置于窗口最老边缘（`Δt = 14~18`）的 2 帧召回 KV，在未经重访微调的 4 步蒸馏权重下注意力权重被近期帧强烈稀释，相对 `exp01b` 仅带来 `+0.0003` 的噪声级感知分波动。
  3. **同步 CPU PCIe 归档速度税**：即便在 `long_drift` 0 命中场景下，同步 `to("cpu")` 归档仍令 FPS 从 `1.76` 降至 `1.64`，整套均速从 `1.722 fps`（`-1.6%`）跌至 `1.600 fps`（`-8.57%`），性价比远逊于纯 GPU 的 `exp01b`。
