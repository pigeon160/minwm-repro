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

### 1.5 实测 A/B 结果（待 Colab L4 实跑回填）

| 维度 | 指标 | `baseline` | `exp01_attn_sink` | Δ / 变化率 | 是否达标 |
| --- | --- | --- | --- | --- | --- |
| ① 驱逐边界冲击 | 锐度谷值比（均值 / 最差） | `0.6344` / `0.3799` | `[待 L4 实测]` | `[待填]` | `[待判]` |
| ① 驱逐边界冲击 | 突变 MAE 峰值（均值 / 最差） | `14.7198` / `17.0867` | `[待 L4 实测]` | `[待填]` | `[待判]` |
| ② 清晰度保持率 | 保持率（均值 / 最差） / 骤糊帧 | `1.0204x` / `0.6621x` \| `88f` | `[待 L4 实测]` | `[待填]` | `[待判]` |
| ③ 重访一致性 | PSNR / SSIM \| 感知综合分 | `10.064 dB` / `0.2754` \| `0.430` | `[待 L4 实测]` | `[待填]` | `[待判]` |
| ④ 硬件效率 | 稳态 DiT FPS / DiT 峰值显存 | `1.75 fps` / `13.93 GiB` | `[待 L4 实测]` | `[待填]` | `[待判]` |
| 自证审计 | 每题拦截驱逐次数 / slot0 `max_diff` | — | `[待 L4 实测]` | — | `[待判]` |

### 1.6 人工观片复盘区（待 L4 产出 `*_hud.mp4` 后填写）
- `long_drift`（重点看 `F=77~82` 5 秒处是否消除闪屏/骤糊）：`[待人工观片填写]`
- `spatial_revisit`（重点看 `F=77~82` 及 `F=133~136` 重访一致性）：`[待人工观片填写]`
- `high_freq_action`（重点看跨驱逐大幅转向是否引入拖影或首帧鬼影）：`[待人工观片填写]`
- `occlusion_recovery`（重点看 `F=77~82` 骤糊改善与 `F=125~128` 扫回几何畸变）：`[待人工观片填写]`
- **终审结论**：`[待定：PASS / PARTIAL / FAIL，是否保留进后续组合]`

---

## 2. 实验二：`exp02`（暂缓占位区）

> **当前状态**：暂缓设计与实现，待 `exp01_attn_sink` 在 Colab L4 跑出实测 A/B 数据并完成人工观片复盘后，再基于剩余主病灶拍板 `exp02` 方向。

- **候选方向备忘（结合第 1.2 节源码探路结论）**：
  - 候选 A：长程 3D RoPE 窗口相对时间索引修正（解决 `current_start // frame_seqlen >= 20` 跨出训练窗口的时间外推，需处理 `kv_cache["k"]` 已静态烘焙 RoPE 的约束）；
  - 候选 B：结合 `exp01` 首帧锚点的重访/遮挡场景优化（例如多帧 sink 或视角相似度检索关键帧回注，利用 PRoPE $P_t P_s^{-1}$ 的天然全局几何不变性）。
- **实验假设 / 实现路径 / A/B 结果**：`[待 exp01 复盘后开启]`
