# minWM（Wan2.1-1.3B）学习复现与推理期 KV Cache 实验笔记

这是我在学习因果视频世界模型 [shengshu-ai/minWM](https://github.com/shengshu-ai/minWM)（`Wan2.1-1.3B` Action2V 支线）时整理的本地复现与实验记录。主要内容包括：如何在单张 Colab L4（22 GiB）上跑通推理和 Profiling、读源码排查约 5 秒处滑窗驱逐闪屏的原因，以及在不重新训练的前提下，顺手做的几个 KV Cache 小改动实验的成败过程。

> **说明**：这只是一份个人学习与复现笔记。所有改动均以只读外挂脚本形式放在 `repro_work/` 下，未修改上游 `./minWM/` 代码；实验仅在 4 条固定的测试轨迹上完成，不涉及重新训练，也不代表通用泛化结论。

相关详细记录：
- [全流程复现与实验总结 (`repro_work/docs/final_report.md`)](repro_work/docs/final_report.md)
- [Phase 6 五组实验详细记录 (`repro_work/docs/exp_log.md`)](repro_work/docs/exp_log.md)
- [压力测试与观片排查记录 (`repro_work/docs/failure_analysis.md`)](repro_work/docs/failure_analysis.md)
- [评测脚本与指标说明 (`repro_work/docs/eval_protocol.md`)](repro_work/docs/eval_protocol.md)
- [源码张量流梳理 (`repro_work/docs/tensor_flow.md`)](repro_work/docs/tensor_flow.md)

---

## 折腾过程与观察记录

整个过程大致按下面的顺序推进：

1. **跑通环境与单卡 L4 显存避坑**
   - 本地纯 CPU 跑通了因果掩码、Rolling KV Cache / 3D VAE 缓存等价性、以及梯度流检查（`repro_work/tests/`），然后在 Colab L4 和 A100 上分别验证了推理和 1-Batch Overfit。
   - 在 22 GiB L4 上直接跑会 OOM，原因是 `umt5-xxl`（`10.58 GiB`）、DiT（`2.78 GiB`）和两套 20 帧 KV Cache（`10.78 GiB`）同时驻留显存。把文本编码提前算完卸载回 CPU、解码前再卸掉 DiT/KV 并改用 `4` 帧分块 `cached_decode` 后，L4 峰值显存降到了 `13.93 GiB`，可以稳定跑完 36 latent 帧（141 像素帧，约 8.8 秒）。
2. **发现 5 秒处（`LAT=20 / F=77~82`）滑窗驱逐闪屏**
   - 跑长序列压力测试时发现，视频播到约 5 秒附近经常突然闪一下或变糊。
   - 查源码看到 `local_attn_size=20` 但默认 `sink_size=0`，第一次滑窗左移会把开头 4 帧（含初始光照和视场信息）整个丢掉。为了后面对比不跑偏，先把 4 条测试轨迹、指标脚本和随机种子（`seed=42`）用 SHA-256 锁定在 `repro_work/eval/` 下作为基线。
3. **实验 `exp01`（静态 Attention Sink）：闪屏没了，但 5 秒后越跑越糊**
   - 打开 `sink_size=1` 并让主 `kv_cache` 与 `prope_kv_cache` 同步锁步保留第 0 帧后，5 秒处的闪屏基本消失（驱逐锐度谷值均值 `0.6344 -> 0.9118`），但 5 秒之后 `long_drift` 和 `occlusion_recovery` 会持续发糊（清晰度保持率从 `1.0204x` 掉到 `0.8827x`）。
4. **查 3D RoPE 与 PRoPE 源码，定位时间外推问题**
   - 翻看 `causal.py` / `rope.py` / `prope.py` 发现：`kv_cache["k"]` 存进去之前已经把绝对时间帧号 `t=0` 静态烘焙进去了，跨过 20 帧后槽位 0 与当前块的相对时间差变成 $\Delta t = 21\sim 35$，超出了训练时的 20 帧窗口范围。
   - 同时发现 Wan2.1 的 3D RoPE 在 `head_dim=128` 上是按 `[T, H, W] = [44, 42, 42]` 实数通道正交切分的，时间通道可以单步乘复数相位差精确重映射到新帧号，不影响空间 H/W 通道；而 `prope_kv_cache` 存的是 $P_s^{-1}$，跨长距离本来就满足 $P_t P_s^{-1}$，不需要重算。
5. **实验 `exp02`（位姿感知 CPU KV 召回）：不糊了，但重访提升很微弱且降速**
   - 尝试把被驱逐的历史帧归档到 CPU，在相机回到相近位姿（`d_trans <= 0.25`, `d_rot <= 10°`）时召回 `TOP_K=2` 帧并做时间 RoPE 重映射塞回最老的槽位。结果没有出现发糊，但重访感知分只涨了 `+0.0035`，同步拷贝到 CPU 反而让稳态 FPS 降了 `7.66%`。
6. **实验 `exp01b`（动态时间 RoPE 重映射 Sink）：同时解掉了 5 秒闪屏和 5 秒后发糊**
   - 回到 `exp01` 的思路，只在 GPU 留一份第 0 帧 `k` 的只读快照（`+0.134 GiB`），进入驱逐期后每块推理前把槽位 0 的前 44 维时间通道重映射到 `t_dst = f_start - 16`（让 $\Delta t$ 落在 `[16, 19]` 合法区间）。
   - 实测下来 5 秒驱逐谷值进一步升到 `0.9410`，突变 MAE 从 `14.72` 降到 `9.54`，清晰度保持率回到 `1.0285x`（前 3 条轨迹骤糊帧为 `0`），速度只慢了 `1.60%`。
7. **实验 `exp03`（`exp01b` + `exp02` 合体）：不如单用 `exp01b`**
   - 把槽位 `0` 给 Sink、槽位 `1..2` 给位姿召回后，连续滚动历史被从 15 帧压到 13 帧，清晰度保持率反而从 `1.0285x` 掉回 `0.9998x`，重访分几乎没变（`+0.0003`），速度还多了 `-7%` 损耗，所以最后没有保留这个组合。

---

## 实测数据汇总

以下数据均直接来自 `repro_work/reports/` 下 5 份 `eval_report.json`（测试环境：Colab `NVIDIA L4 22.03 GiB`，`sdpa_fallback`，`seed=42`，`36` latent 帧 / `141` 像素帧 @ `480×832`）。

![Phase 6 五组实验实测对比](repro_work/assets/phase6_ablation_summary.png)

### 五组变体汇总

| 变体 | 驱逐锐度谷值（均值 / 最差 ↑） | 驱逐突变 MAE（均值 / 最差 ↓） | 清晰度保持率（均值 / 最差 ↑） | 骤糊总帧数（↓） | 重访感知分（均值 \| `spa` / `occ` ↑） | 稳态 DiT FPS | DiT 峰值显存 | 备注 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `baseline` ([JSON](repro_work/reports/phase5/eval_report.json)) | `0.6344` / `0.3799` | `14.7198` / `17.0867` | `1.0204x` / `0.6621x` | `88` | `0.4300` \| `0.420` / `0.441` | `1.750` | `13.930 GiB` | 上游默认（`sink_size=0`） |
| `exp01_attn_sink` ([JSON](repro_work/reports/phase6_exp01/eval_report.json)) | `0.9118` / `0.8550` | `10.6930` / `15.2918` | `0.8827x` / `0.4148x` | `106` | `0.4390` \| `0.422` / `0.455` | `1.724` (`-1.49%`) | `13.930 GiB` | 5s 闪屏消失，5s 后发糊 |
| `exp02_pose_kv_retrieval` ([JSON](repro_work/reports/phase6_exp02/eval_report.json)) | `0.6343` / `0.3799` | `14.7202` / `17.0878` | `1.0188x` / `0.6753x` | `80` | `0.4335` \| `0.427` / `0.440` | `1.616` (`-7.66%`) | `13.930 GiB` | 不发糊，但重访收益微弱且降速 |
| `exp01b_rope_remapped_sink` ([JSON](repro_work/reports/phase6_exp01b/eval_report.json)) | `0.9410` / `0.8352` | `9.5361` / `13.8724` | `1.0285x` / `0.5713x` | `93`（前 3 题全 `0`） | `0.4342` \| `0.411` / `0.458` | `1.722` (`-1.60%`) | `14.064 GiB` | 综合表现最好，保留作为实验结果 |
| `exp03_sink_pose_hybrid` ([JSON](repro_work/reports/phase6_exp03/eval_report.json)) | `0.9410` / `0.8352` | `9.5361` / `13.8724` | `0.9998x` / `0.5424x` | `102`（前 3 题全 `0`） | `0.4345` \| `0.410` / `0.459` | `1.600` (`-8.57%`) | `14.064 GiB` | 压缩近邻历史且更慢，未采用 |

### `baseline` vs `exp01b` 逐考题明细

| 考题 | 轨迹 | 驱逐锐度谷值（`base -> exp01b`） | 驱逐突变 MAE（`base -> exp01b`） | 清晰度保持率（`base -> exp01b`） | 骤糊帧数（`base -> exp01b`） | 重访感知分（`base -> exp01b`） |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `long_drift` | `w*35` | `0.3799 -> 0.9390` | `17.0867 -> 5.8238` | `1.2177x -> 1.0854x` | `3 -> 0` | — |
| `spatial_revisit` | `l*14,w*3,s*3,j*14,w*1` | `0.8469 -> 1.0347` | `12.2341 -> 8.5663` | `0.9309x -> 1.0866x` | `0 -> 0` | `0.4196 -> 0.4107` |
| `high_freq_action` | `l*6,j*8,w*4,l*6,s*4,j*7` | `0.8697 -> 0.9551` | `15.2484 -> 13.8724` | `1.2708x -> 1.3707x` | `0 -> 0` | — |
| `occlusion_recovery` | `j*12,k*4,i*4,l*12,w*3` | `0.4410 -> 0.8352` | `14.3099 -> 9.8819` | `0.6621x -> 0.5713x` | `85 -> 93` | `0.4405 -> 0.4576` |

---

## 局限性与反思

- **测试样本很有限**：只在 4 条固定轨迹、单一随机种子（`seed=42`）和 `36` latent 帧长度下测过，更长序列（例如 20 秒以上）或不同场景分布下的表现尚未验证。
- **单题仍有退化**：在 `occlusion_recovery`（大幅偏转加俯仰）上，`exp01b` 的清晰度保持率（`0.5713x`）和骤糊帧数（`93`）仍略差于基线（`0.6621x` / `85`），`spatial_revisit` 的重访感知分也略有回落（`0.4196 -> 0.4107`）。
- **免训练空间重访的天花板**：`exp02` 和 `exp03` 说明，在 4 步 DMD 蒸馏权重下，模型对窗口最老边缘的注意力本身就比较弱，单靠推理期把历史帧塞回缓存边缘很难明显改善大角度闭环重访；想真正解决这个问题大概率还是要在训练或微调阶段改掩码。
- **工程层面仍有开销**：Colab L4 上未编译 `flash-attn`，走的是 PyTorch 原生 `sdpa_fallback`；`exp02`/`exp03` 的 CPU 归档用了同步拷贝，没有做异步 pinned memory 优化。

---

## 目录结构

```text
minwm_workspace/
├── README.md                                  # 本说明文档
├── AGENTS.md                                  # 工作区约束（只读边界与防踩坑记录）
├── REPRO_SPEC.md                              # 复现阶段规划说明
├── minWM/                                     # 上游 shengshu-ai/minWM（已忽略，保持只读）
└── repro_work/
    ├── assets/
    │   └── phase6_ablation_summary.png        # 由 5 份 JSON 生成的对比图
    ├── colab/                                 # Colab L4 / A100 环境、冒烟、Profiling 与压测脚本
    ├── docs/                                  # 源码梳理、审计、观片记录与实验台账
    ├── eval/                                  # 锁定的 4 考题评测脚本与 harness.sha256
    ├── experiments/                           # 4 个免训练 KV Cache 外挂实验插件（exp01/01b/02/03）
    ├── reports/                               # Phase 2–6 归档的 JSON 与 Markdown 报告
    ├── scripts/
    │   └── plot_ablation_summary.py           # 读取 5 份 JSON 重画对比图的脚本
    └── tests/                                 # 本地纯 CPU 缩微配置不变量测试（pytest）
```

---

## 运行与复现命令

### 1. 拉取上游只读仓库
```bash
git clone https://github.com/shengshu-ai/minWM.git ./minWM
git -C ./minWM checkout 2a54f4da5ffc9676c02bb61aa1a2cb22a52a84ff
```

### 2. 本地校验与重画图表
```bash
# 校验评测脚本的 SHA-256 哈希是否未被改动
bash repro_work/eval/lock_harness.sh --verify

# 本地纯 CPU 缩微冒烟测试（不下载 1.3B 权重）
.venv/bin/python repro_work/eval/run_eval.py \
  --variant exp01b_rope_remapped_sink \
  --variant-plugin repro_work/experiments/exp01b_rope_remapped_sink.py \
  --baseline-report repro_work/reports/phase5/eval_report.json \
  --dry-run-cpu

# 根据归档 JSON 重新生成对比图
python3 repro_work/scripts/plot_ablation_summary.py
```

### 3. 单卡 Colab L4 运行 `exp01b`
权重默认下载到临时盘 `/content/checkpoints`（首次运行去掉 `--skip-download`），轻量日志和样片同步到 `--drive-out`：

```bash
python3 repro_work/eval/run_eval.py \
  --variant exp01b_rope_remapped_sink \
  --variant-plugin repro_work/experiments/exp01b_rope_remapped_sink.py \
  --baseline-report repro_work/reports/phase5/eval_report.json \
  --ckpt-dir /content/checkpoints \
  --output-dir /content/repro_outputs/phase6_exp01b_rope_remapped_sink \
  --drive-out /content/drive/MyDrive/minwm_repro/phase6 \
  --vae-chunk-frames 4 \
  --skip-download \
  --auto-unassign
```

---

## 致谢

- 本项目基于 [shengshu-ai/minWM](https://github.com/shengshu-ai/minWM)（Commit `2a54f4da5ffc9676c02bb61aa1a2cb22a52a84ff`）与 [Wan2.1](https://github.com/Wan-Video/Wan2.1) 开展学习与复现，感谢上游作者开源完整的模型代码与权重。
- 感谢 Gemini 在本次源码梳理、测试脚本编写、实验排查与文档整理过程中的协助。
