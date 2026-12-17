# Colab 极简启动说明（Phase 2：L4 Sanity & A100 Overfit）

> **铁律提醒**：所有大模型权重与临时 LMDB 均落在 Colab 本地临时盘（`/content/checkpoints`、`/content/overfit_lmdb`），**严禁**写入 Google Drive；Drive 仅持久化轻量产物（`.mp4`、`.json`、`.csv`、日志）。

---

## 1. 挂载 Google Drive 与准备代码（Notebook Cell 1，L4 / A100 通用）

```python
from google.colab import drive
drive.mount("/content/drive")
```

```bash
# 将你的工作区拉取到 /content/minwm_workspace（或从你的 Git 仓库 clone）
# 并确保上游只读仓库位于 /content/minwm_workspace/minWM
mkdir -p /content/minwm_workspace
cd /content/minwm_workspace
# 若尚未克隆上游仓库：
git clone https://github.com/shengshu-ai/minWM.git minWM
git -C minWM checkout 2a54f4da5ffc9676c02bb61aa1a2cb22a52a84ff
```

---

## 2. Colab L4 (24GB)：4 步交互推理 Sanity 验证

```bash
# Cell 2：环境初始化（严禁源码编译 flash-attn；无匹配预编译包自动显式回退至 SDPA）
bash /content/minwm_workspace/repro_work/colab/setup_colab.sh \
  --minwm-dir /content/minwm_workspace/minWM \
  --ckpt-dir /content/checkpoints \
  --drive-out /content/drive/MyDrive/minwm_repro \
  --mode infer

# Cell 3：运行 4 步 DMD 交互推理 Sanity（自动拉取权重至 /content/checkpoints、显式启用 EMA、自动质检并同步至 Drive）
python3 /content/minwm_workspace/repro_work/colab/run_l4_sanity.py \
  --minwm-dir /content/minwm_workspace/minWM \
  --ckpt-dir /content/checkpoints \
  --stage stage3_ar_dmd \
  --num-samples 2 \
  --seed 0 \
  --drive-out /content/drive/MyDrive/minwm_repro \
  --auto-unassign
```

> **说明**：
> - `stage3_ar_dmd` 会显式传入 `inference.prefer_ema=True`（优先读取 EMA / `aux/generator_ema` 权重）并打印 checkpoint 顶层 key 探针结果。
> - 如需切换测 `stage2_ar_ode`，传 `--stage stage2_ar_ode` 即可，脚本会自动同时建立 `stage2_ar_ode/model.pt`（config 约定）与 `stage2a_ar_ode/model.pt`（README 约定）软链。
> - 调试阶段若不希望跑完立刻释放实例，去掉 `--auto-unassign` 即可。

---

## 3. Colab A100 (40GB+)：1-Batch Overfit 最小训练闭环

```bash
# Cell 2：训练模式环境初始化（含 lmdb / peft / scipy）
bash /content/minwm_workspace/repro_work/colab/setup_colab.sh \
  --minwm-dir /content/minwm_workspace/minWM \
  --ckpt-dir /content/checkpoints \
  --drive-out /content/drive/MyDrive/minwm_repro \
  --mode train

# Cell 3：运行 1-Batch Overfit（150 steps，自动生成 4 条合法格式 LMDB 样本，导出 Loss 曲线与重建 .mp4 至 Drive）
python3 /content/minwm_workspace/repro_work/colab/run_a100_overfit.py \
  --minwm-dir /content/minwm_workspace/minWM \
  --ckpt-dir /content/checkpoints \
  --lmdb-dir /content/overfit_lmdb \
  --num-samples 4 \
  --steps 150 \
  --log-interval 10 \
  --fixed-noise \
  --drive-out /content/drive/MyDrive/minwm_repro \
  --auto-unassign
```

> **说明**：
> - 默认使用 `256×448` / `12` latent 帧（3 个因果块）加速验证收敛曲线；若需按全分辨率 `480×832` / `20` latent 帧测试，追加 `--height 480 --width 832 --num-frames 20`。
> - 产物将自动同步到 `/content/drive/MyDrive/minwm_repro/a100_overfit/`（含 `loss_curve.json`、`loss_curve.csv`、`gt_sample0.mp4`、`recon_step0000.mp4`、`recon_step0149.mp4`）。
