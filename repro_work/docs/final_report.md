# `minWM`（`Wan2.1-1.3B` Action2V）复现与推理期 KV Cache 优化记录

> **记录范围**：Phase 1（源码梳理与环境记录）→ Phase 6（五组对照实验与汇总）  
> **上游只读基线**：`shengshu-ai/minWM`（分支 `main`，精确 Commit `2a54f4da5ffc9676c02bb61aa1a2cb22a52a84ff`，`git -C ./minWM status --short` 全程为空）  
> **保留实验方案**：**`exp01b_rope_remapped_sink`**（[exp01b_rope_remapped_sink.py](../experiments/exp01b_rope_remapped_sink.py)）——在 4 条锁定测试轨迹上，以 `+0.134 GiB` 显存与 `-1.60%` 速度开销，将 5 秒跨窗驱逐锐度谷值从 `0.6344` 提升至 `0.9410`（`+0.3066`）、突变 MAE 从 `14.72` 降至 `9.54`（`-35.2%`），整体清晰度保持率保持在 `1.0285x`（基线 `1.0204x`）。

---

## 1. 项目目标与零侵入工程约束

本项目聚焦 `shengshu-ai/minWM` 的 **`Wan2.1-1.3B`（Action2V + PRoPE 相机控制）** 支线，在“**本地纯 CPU 开发机 + Google Colab L4 (22.03 GiB) / A100**”双端环境下，完成源码梳理、不变量测试、硬件级 Profiling、压力测试排查、只读评测锁定和推理期 KV Cache 小实验：

1. **上游仓库绝对只读**：严禁修改 `./minWM/` 任何文件；全部测试、脚本、文档与 Phase 6 实验插件物理隔离于 `repro_work/` 下，通过 `PYTHONPATH` 与运行期 Monkey-Patch / Hook 零侵入接入。
2. **评测裁判尺物理锁死**：Phase 5 构建纯 NumPy 零外网依赖的 4 考题 × 4 维评测脚手架（`repro_work/eval/`），由 [harness.sha256](../eval/harness.sha256) 与 [lock_harness.sh](../eval/lock_harness.sh) 锁死；`run_eval.py` 每次运行前自动核验全部 5 个核心文件的 SHA-256 哈希，杜绝评测口径漂移。
3. **Colab 防烧钱与显存红线**：大模型权重仅落盘临时 SSD（`/content/checkpoints`），严禁写入 Google Drive；不源码编译 `flash-attn`，显式记录 `sdpa_fallback` 与 `flex_attention` 后端状态，零静默降级。

---

## 2. 全链路工程验证与 L4 显存 / 性能画像（Phase 1–3）

### 2.1 Phase 1–2：核心机制冻结与硬不变量闭环
- **源码考古与张量流**：完成 [env_manifest.md](env_manifest.md) 与 [tensor_flow.md](tensor_flow.md)，定位 3D Causal VAE 流式切片、DiT PRoPE 相机条件注入、Block-wise 因果掩码、Rolling KV Cache 与 3D RoPE 五大承重墙模块。
- **纯 CPU 缩微硬不变量测试**：`repro_work/tests/` 下因果性、KV/VAE 缓存等价性与蒸馏梯度流 3 组 `pytest` 全绿。
- **双卡最小闭环**（[phase2_summary.md](phase2_summary.md)）：
  - **L4 4-Step DMD Sanity**：`stage3_ar_dmd/model.pt` 仅含 `["generator"]` 键，60/60 `prope_o` 参数全部非零有限；2 样本 77 像素帧全部通过质量审计。
  - **A100 40GB 1-Batch Overfit**：150 步训练 Loss 从 `0.355307` 降至 `0.000858`（下降比 `0.0025`），`prope_o_grad_norm` 全程畅通，峰值显存 `13.90 GB`。

### 2.2 Phase 3–4：显存账单与 L4 低显存长程推理架构
在 `NVIDIA L4 (22.03 GiB)` 上，上游默认将 `umt5-xxl`（`10.582 GiB`）常驻 GPU，叠加上 DiT（`2.775 GiB`）与双套 20 帧 KV Cache（`kv_cache + prope_kv_cache`，合计 `10.781 GiB`）会直接 OOM。通过三项工程优化，成功将 36 latent 帧（141 像素帧 ≈ 8.8s @ `480×832`）超长生成稳定压入低成本 L4：

| 阶段 / 模块 | 优化措施 | L4 实测峰值显存 | 关键耗时 / 性能实测 |
| --- | --- | --- | --- |
| `umt5-xxl` 文本编码 | 一次性编码 4 条考题后立即卸载回 CPU | `10.828 GiB` | 释放后 GPU 归零 |
| DiT + 双套 20f KV Cache | 编码阶段与解码阶段隔离，窗口严格锁定 `local_attn_size=20` | **`13.930 GiB`** | 稳态 **`1.750 fps`**（`sdpa_fallback`，A100 80GB 参考 `6.719 fps` / `self_attn` 占 `88.1%`） |
| 3D Causal VAE 解码 | 先卸载 DiT 与双套 KV，再以 `--vae-chunk-frames 4` 流式 `cached_decode` | **`4.191 GiB`**（较整段 20f 解码 `7.115 GiB` 降 `~2.9 GiB`） | 单题 141 帧解码均值 `27.105 s` |

---

## 3. Phase 4–5：压力测试故障定性与锁死基准

通过 Phase 4 压力测试与人工一手观片（[failure_analysis.md](failure_analysis.md)），并升级锁死为 Phase 5 4 考题基准（[eval_protocol.md](eval_protocol.md)、[eval_summary.md](../reports/phase5/eval_summary.md)），精准捕获两大核心翻车边界：

1. **5 秒处（`LAT=20 / F=77~82`）驱逐断崖（头号实锤病灶）**：
   - `CausalWan21Model.__init__` 默认 `sink_size=0`（[causal.py:L113](https://github.com/shengshu-ai/minWM/blob/2a54f4da5ffc9676c02bb61aa1a2cb22a52a84ff/minwm/modeling/wan21/causal.py#L113)），跨过 20 帧窗口首次左移驱逐时将第 0 帧视觉锚点一并丢弃；
   - 肉眼表现为约 5 秒处画面突然闪屏/骤糊；锁死基线 4 题驱逐锐度谷值均值仅 **`0.6344`**（`long_drift` 跌至 **`0.3799`**），突变 MAE 峰值均值高达 **`14.7198`**（`long_drift` 冲至 **`17.0867`**）。
2. **跨驱逐空间重访与大角度遮挡退化**：
   - 42° 大角度离开闭环（`spatial_revisit`）与 36° 左转 + 12° 俯仰遮挡扫回（`occlusion_recovery`）跨越 `LAT=20` 后，基线重访感知综合分仅 `0.420 / 0.441`（均值 `0.4300`），且 `occlusion_recovery` 清晰度保持率跌至 `0.66x`（连续 `85f` 锐度跌破 60%）。

---

## 4. Phase 6：五组对照实验记录与观察

所有 Phase 6 变体均在相同 L4 硬件、相同锁定测试集（`harness.sha256` 校验 `verified`）与 `seed=42` 下执行对照（完整记录见 [exp_log.md](exp_log.md)）：

### 4.1 五组变体实测总表（Colab L4 真实 1.3B 权重）

| 变体 | ① 驱逐谷值比 (均值/最差) | ① 突变 MAE (均值/最差) | ② 清晰度保持率 / 骤糊总帧 | ③ 重访感知分 (`均值 \| spa / occ`) | ④ 稳态 FPS / DiT 显存 | 结论备注 |
| --- | --- | --- | --- | --- | --- | --- |
| `baseline` | `0.6344` / `0.3799` | `14.7198` / `17.0867` | `1.0204x` / `88f` | `0.4300` \| `0.420` / `0.441` | `1.750 fps` / `13.930 GiB` | 上游锁定基线 |
| `exp01_attn_sink` | `0.9118` / `0.8550` | `10.6930` / `15.2918` | `0.8827x` / `106f` | `0.4390` \| `0.422` / `0.455` | `1.724 fps` (`-1.49%`) / `13.930 GiB` | 5s 闪屏改善，5s 后发糊 |
| `exp02_pose_kv_retrieval` | `0.6343` / `0.3799` | `14.7202` / `17.0878` | `1.0188x` / `80f` | `0.4335` \| `0.427` / `0.440` | `1.616 fps` (`-7.66%`) / `13.930 GiB` | 重访收益微弱且降速 |
| `exp01b_rope_remapped_sink` | `0.9410` / `0.8352` | `9.5361` / `13.8724` | `1.0285x` / `93f` (`前3题全0f`) | `0.4342` \| `0.411` / `0.458` | `1.722 fps` (`-1.60%`) / `14.064 GiB` | 综合表现最好，保留 |
| `exp03_sink_pose_hybrid` | `0.9410` / `0.8352` | `9.5361` / `13.8724` | `0.9998x` / `102f` (`前3题全0f`) | `0.4345` \| `0.410` / `0.459` | `1.600 fps` (`-8.57%`) / `14.064 GiB` | 不如单用 `exp01b`，未采用 |

### 4.2 实验排查过程与观察总结
1. **3D RoPE 与 PRoPE 相机位姿的正交解耦与静态烘焙性质**：
   - `kv_cache["k"]` 按 `[T, H, W] = [22, 21, 21]` 复数通道（实数 `44 / 42 / 42`）正交切分，写入前静态烘焙 3D RoPE；`prope_kv_cache["k"/"v"]` 写入前静态烘焙逆投影矩阵 $P_s^{-1}$，查询侧仅依赖 $P_t$，天然满足全局 SE(3) 相对分解 $P_t P_s^{-1}$。
   - 因此对已缓存 Key 仅需在前 44 维时间通道上乘以单位复数相位差 $\text{freqs}_T[t_{\text{dst}}] \cdot \overline{\text{freqs}_T[t_{\text{src}}]}$ 即可 1 步精确重映射时间帧号（本地单测 `bf16` 从 `t=0` 快照重映射误差为 `0.0`，后 84 维 H/W 空间通道零改动）。
2. **`exp01 -> exp01b` 单变量对照（验证 5 秒后变糊原因）**：
   - `exp01`（静态 `t=0` 钉死首帧）消除了 5 秒处闪屏，但在 5 秒后因槽位 0 与当前块的相对时间差进入 $\Delta t = 21\sim 35$ OOD 区间，引发 `long_drift` 与 `occlusion_recovery` 延迟持续变糊（保持率跌至 `0.8827x`）；
   - `exp01b` 仅增加“从 30 层只读 GPU `t=0` 快照一次性将槽位 0 重映射至 `t_dst = f_start - 16`（使 16 帧历史单调连续、$\Delta t \in [16, 19]$ 合法）”，清晰度保持率恢复至 `1.0285x`（前 3 题骤糊帧清零），驱逐谷值进一步升至 `0.9410`、MAE 降至 `9.54`。
3. **`exp02` 与 `exp03` 暴露出的免训练 KV 注入局限**：
   - **近邻历史压缩损耗**：20 帧窗口内同时占据槽位 `0`（Sink）与槽位 `1..2`（召回），把连续滚动历史从 `15f` 压薄至 `13f`，削弱了 `exp03` 的清晰度保持率（`1.0285x -> 0.9998x`，`occlusion` 骤糊 `93f -> 102f`）；
   - **4 步 DMD 强近因偏置**：未经重访微调的 4 步蒸馏权重对窗口最老边缘（`Δt=14~19`）注意力稀释严重，免训练边缘注入仅带来 `+0.0003 ~ +0.0035` 的噪声级感知分波动；
   - **同步 CPU PCIe 归档速度损耗**：同步 `to("cpu")` 归档即使在 0 命中的 `long_drift` 上也会产生约 `-5.6%` 的速度损耗，使 `exp03` 整套降速达 `-8.57%`。

### 4.3 后续可尝试的改进方向
1. **推理期使用**：在 `Wan2.1-1.3B` 流式长程推理中可以挂载 `exp01b_rope_remapped_sink`（无需重训、L4 仅 `+0.134 GiB` / `-1.6%` FPS，能明显缓解 5 秒跨窗闪屏），但需注意其在未测试的长序列和复杂遮挡场景下仍需更多验证。
2. **训练/微调期探索**：若想真正改善大跨度闭环重访（`spatial_revisit` / `occlusion_recovery`）的几何与纹理还原，仅靠推理期在窗口边缘插入 KV 效果有限，后续可尝试在 Stage 2/3 训练或轻量 LoRA 微调中显式引入带位姿检索历史槽位的训练掩码，以缓解 4 步 DMD 的近因偏置。
3. **工程加速**：若未来配合微调权重重新启用 CPU Pose Memory Bank，需将归档改造为异步 `pinned memory + 独立 CUDA Stream` 隐藏 PCIe 拷贝延迟，并测试预编译 `flash-attn` 以加速 `self_attn`（占 DiT 总耗时 `88.1%`）。

---

## 5. 复现命令速查

### 5.1 本地纯 CPU 验锁与冒烟自检
```bash
# 1. 核验 Phase 5 评测脚手架 SHA-256 哈希锁（必须全部 OK）
bash repro_work/eval/lock_harness.sh --verify

# 2. 核验上游 ./minWM/ 保持只读干净
git -C ./minWM status --short

# 3. 本地纯 CPU 冒烟运行 exp01b（自动执行哈希锁校验与 A/B 对比）
.venv/bin/python repro_work/eval/run_eval.py \
  --variant exp01b_rope_remapped_sink \
  --variant-plugin repro_work/experiments/exp01b_rope_remapped_sink.py \
  --baseline-report repro_work/reports/phase5/eval_report.json \
  --dry-run-cpu
```

### 5.2 Colab L4 运行 `exp01b_rope_remapped_sink`
```bash
# 权重仅落盘 Colab 临时 SSD (/content/checkpoints)；若首次运行请去掉 --skip-download
python3 repro_work/eval/run_eval.py \
  --variant exp01b_rope_remapped_sink \
  --variant-plugin repro_work/experiments/exp01b_rope_remapped_sink.py \
  --baseline-report repro_work/reports/phase5/eval_report.json \
  --output-dir /content/repro_outputs/phase6_exp01b_rope_remapped_sink \
  --drive-out /content/drive/MyDrive/minwm_repro/phase6 \
  --skip-download \
  --auto-unassign
```
