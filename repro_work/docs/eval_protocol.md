# Phase 5 标准评测协议与基线锁死规程（Wan2.1-1.3B Action2V）

> **核心原则（评测物理隔离）**：本协议定义并锁死了 `minWM`（`Wan2.1-1.3B` 支线）在低成本 `NVIDIA L4 (22 GiB)` 上的唯一官方 A/B 考卷。一旦完成基线实跑并锁定 `repro_work/eval/harness.sha256`，后续 Phase 6 及任何算法实验**严禁**修改 `eval_suite.json`、`metrics.py`、`run_eval.py`、`lock_harness.sh` 与 `video_io.py`。

---

## 1. 4 条锁定考题设计与修正理由

所有考题统一锁定：`seed=42`、`num_frames=36`（141 像素帧 ≈ 8.8s @ 16fps）、`480×832` 分辨率、`local_attn_size=20`、`num_frame_per_block=4`、`--vae-chunk-frames 4`。

| 用例名 | 锁定轨迹（35 步 = 36f） | 重访位姿帧 / 闭环误差 | 设计与修正理由（源自 Phase 4 实测归因） |
| --- | --- | --- | --- |
| `long_drift` | `w*35` | 无 | **保留基准**：持续直行跨越 `LAT=20 / F=77` 驱逐边界。Phase 4 实测在 `F=77~80` 出现 3 帧瞬时骤糊与 `F=78` 运动 MAE 飙升至 `17.09`，精准命中 `blocks.py` 中 `sink_size=0` 原地驱逐失配。 |
| `spatial_revisit` | `l*14,w*3,s*3,j*14,w*1` | `LAT=34`（`F=133~136`）<br>`err < 1e-15` | **大幅增强**：修正 Phase 4 中 `w*17,s*17` 位移偏小未离场的缺陷；改为 **42° 大角度右转 + 0.24 单位前进离开**，跨越 `LAT=20` 驱逐边界后精确后退并左转 42° 闭环，逼出真实长距重访失忆边界。 |
| `high_freq_action` | `l*6,j*8,w*4,l*6,s*4,j*7` | 无 | **大幅增强**：彻底消除 Phase 4 中 `l*2,j*2`（单向仅 6°）在单个 4 帧因果块内正反抵消的问题；改为**跨块 18°~24° 连续急转 + 急停急进切换**，并让 `l*6` 大角速度转向直接横跨 `F=77` 驱逐边界。 |
| `occlusion_recovery` | `j*12,k*4,i*4,l*12,w*3` | `LAT=32`（`F=125~128`）<br>`err < 1e-15` | **保留高压力标杆**：36° 左转 + 12° 俯仰移出前景地标后跨驱逐扫回。Phase 4 实测清晰度保持率跌至 `0.66x`、`F=37` 起 85 帧锐度跌破 60%、透视出现微妙走形，是检验改进最硬的试金石。 |

> **大白话说明**：这 4 道考题分别考“一直走 5 秒处会不会闪屏”、“大角度转出去再回来还认不认得原场景”、“猛甩镜头急停会不会撕裂糊掉”、“转头低头遮挡再转回来会不会失忆变形”。如果不把第 2、3 题改难，后面的改进就测不出真本事。

---

## 2. 4 维锁定指标公式与口径

全部指标由 [metrics.py](file:///home/pigeon/ml-week/minwm_workspace/repro_work/eval/metrics.py) 以纯 NumPy 实现，**零外部权重下载、100% 确定性**：

### 维度 ①：驱逐边界冲击（Eviction Boundary Shock）
聚焦首个触发 KV Cache 驱逐的像素帧窗口 `[F_evict, F_evict + 5]`（实跑 `local_attn_size=20` 时精确为 **`F=77~82`**），并与驱逐前 16 帧窗口 `[F_evict - 16, F_evict)` 对比：
- **`eviction_lap_min_ratio_vs_pre`**：$\frac{\min_{t \in [77, 82]} \text{LapVar}(I_t)}{\text{mean}_{t \in [61, 76]} \text{LapVar}(I_t)}$（越接近 `1.0` 越好；越低说明 5 秒处骤糊越严重）。
- **`eviction_mot_mae_peak`** 与 **`eviction_mot_spike_ratio_vs_pre`**：窗口内最大相邻帧像素差 $\max_{t \in [77, 82]} \text{MAE}(I_t, I_{t-1})$ 及其相对驱逐前均值的跳变倍数（越低说明 5 秒处闪屏/跳变越轻）。

### 维度 ②：清晰度保持率与视觉稳定性（Sharpness & Visual Stability）
- **`sharpness_retention_ratio`**：后 20% 帧与前 20% 帧 Laplacian 方差均值之比（越接近 `1.0` 且不跌破 `0.8` 越好）。
- **`blur_drop_frame_count`**：锐度跌破前 20% 均值 60% 的帧数（越少越好）。
- **`luma_drift_abs` / `saturation_drift_abs`**：首尾帧亮度与饱和度绝对漂移量。
- **硬故障审计**：全黑帧、过曝帧、疑似僵死帧计数（任何非零全黑/过曝直接判 Hard Fail）。

### 维度 ③：重访一致性（Revisit Consistency，像素级 + 抗错位感知级）
在闭环目标 latent 对应的 4 个像素帧窗口内，对比 `F=0` 与重访帧：
- **像素级**：`psnr_best_db`（dB，越高越好）、`ssim_best`（`[0, 1]`，越高越好）及 `pose_closure_l_inf_err`（校验轨迹闭环精度）。
- **抗微小位移错位的低频/多尺度感知一致性**：解决 Phase 4 发现的“肉眼语义一致但微小里程计偏移击穿 PSNR”问题，包含 3 个互补子项：
  1. `ms_lowfreq_ssim`：`1/4`、`1/8`、`1/16` 下采样尺度上的平均 SSIM；
  2. `shift_tolerant_cos`：`1/16` 粗尺度下融合 `[RGB + Sobel 结构边缘]`，在 `Δy, Δx ∈ [-2, +2]`（原图约 ±32px 位移容差）内搜索最大零均值余弦相似度；
  3. `color_layout_cos`：`4×4` 空间网格 RGB 均值与标准差布局向量的余弦相似度；
  4. **综合得分 `perceptual_revisit_score`**：$0.45 \cdot \text{clip}(\text{ms\_lowfreq\_ssim}, 0, 1) + 0.35 \cdot \text{clip}(\frac{\text{shift\_tolerant\_cos}+1}{2}, 0, 1) + 0.20 \cdot \text{clip}(\text{color\_layout\_cos}, 0, 1)$。

### 维度 ④：硬件效率（Hardware Efficiency）
- **`dit_steady_fps`**：剔除首块（`block_idx=0`）TTFT 后的稳态 DiT 生成速度（像素帧/秒，越高越好）。
- **`dit_ttft_ms`**：首块生成耗时（毫秒）。
- **`dit_peak_mem_gib`** / **`vae_peak_mem_gib`** / **`t5_peak_mem_gib`**：分阶段峰值显存（GiB，L4 上限 `22 GiB`）。
- **`vae_elapsed_sec`**：3D VAE 分块解码耗时（秒）。

---

## 3. Phase 6+ 实验 A/B 对比判定标准

后续在 Phase 6 中通过 `--variant <name> --variant-plugin <path> --baseline-report <baseline_eval_report.json>` 接入改进实验（**严禁修改 `./minWM/` 或 `repro_work/eval/`**），按以下硬门禁判定是否通过：

1. **硬门禁（任一触发即判 FAIL）**：
   - 出现任意全黑帧、全白过曝帧或 NaN/Inf；
   - `harness.sha256` 哈希校验不通过；
   - 稳态 `dit_steady_fps` 较 Baseline 下降超过 `15%`，或 `dit_peak_mem_gib` 较 Baseline 增加超过 `2.0 GiB`（威胁 L4 显存安全余量）。
2. **有效改进判定（PASS）**：
   - 在满足硬门禁的前提下，目标改进维度取得明确正向提升（例如：驱逐边界 `lap_min_ratio_vs_pre` 提升 `≥ +0.10` 或 `mot_mae_peak` 下降 `≥ 15%`；或重访 `perceptual_revisit_score` 提升 `≥ +0.05`；或 `occlusion_recovery` 清晰度保持率提升 `≥ +0.10`），且其余 3 个维度无明显退化（回撤 `< 5%`）。
3. **人工观片终审**：
   - 任何客观指标通过的变体，必须同步导出带 HUD 样片与 `eval_overview.png` 进行肉眼复核，确认无新增伪影或动作失灵。

---

## 4. 锁文件校验机制

- 生成/刷新锁文件（仅 Phase 5 交付定稿时执行）：
  ```bash
  bash repro_work/eval/lock_harness.sh --write
  ```
- 手动校验锁文件完整性：
  ```bash
  bash repro_work/eval/lock_harness.sh --verify
  ```
- **运行前自动校验**：每次执行 `repro_work/eval/run_eval.py` 时，脚本会自动检测同目录下的 `harness.sha256`；一旦存在，即在加载模型前对所有锁定文件执行 SHA-256 核验，任何篡改立即报错终止，并将校验结果写入 `eval_report.json`。
