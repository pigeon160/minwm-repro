# minWM (Wan2.1-1.3B) 环境冻结与全链路入口清单

> 本文档严格基于上游只读仓库 `./minWM/` 的真实源码生成，聚焦 **`Wan2.1-1.3B`（Action2V + PRoPE 相机控制）** 唯一复现支线。

---

## 1. 上游仓库冻结信息

| 字段 | 值 |
| --- | --- |
| 上游地址 | `https://github.com/shengshu-ai/minWM` |
| 本地路径 | `./minWM/`（**严格只读**） |
| 当前分支 | `main` |
| 精确 Commit Hash | `2a54f4da5ffc9676c02bb61aa1a2cb22a52a84ff` |
| Commit 说明 | `docs: add Wan Action2V bidirectional v2 checkpoint to README` |
| 架构世代 | 新版 `minwm/` 引擎包架构（重构自 commit `b1a6159`，旧目录结构已归档于 tag `v0.1-legacy`） |
| Working Tree 状态 | `clean`（无未追踪/修改文件） |
| 许可证（Wan2.1 支线） | `minwm/` 框架与 `minwm/modeling/wan21/` 均为 Apache-2.0（详见 `minWM/LICENSE`） |

---

## 2. 依赖清单与算子约束

依赖版本全部摘自 [requirements/base.txt](file:///home/pigeon/ml-week/minwm_workspace/minWM/requirements/base.txt)、[requirements/deploy.txt](file:///home/pigeon/ml-week/minwm_workspace/minWM/requirements/deploy.txt)、[INSTALL.md](file:///home/pigeon/ml-week/minwm_workspace/minWM/INSTALL.md) 与 [pyproject.toml](file:///home/pigeon/ml-week/minwm_workspace/minWM/pyproject.toml)。

### 2.1 运行时基础栈

| 组件 | 上游冻结版本 | 备注 |
| --- | --- | --- |
| Python | `3.12` 推荐（`pyproject.toml` 要求 `>=3.10`） | 本地实测 `Python 3.12.3`；官方预编译 `flash-attn` wheel 仅针对 `cp312` + `torch2.9` |
| PyTorch / Torchvision | `torch==2.9.1`, `torchvision==0.24.1` | 绑定 CUDA `12.8` wheels（`nvidia-*-cu12==12.8.*`） |
| Triton / TorchAO | `triton==3.5.1`, `torchao==0.15.0` | `FlexAttention` 编译与底层算子依赖 |
| 扩散与模型生态 | `diffusers==0.35.0`, `transformers==4.56.0`, `accelerate==1.13.0`, `peft==0.17.0`, `safetensors==0.4.5`, `huggingface-hub==0.34.0`, `timm==1.0.26` | `Wan21Model` / `CausalWan21Model` 继承自 `diffusers` 的 `ModelMixin, ConfigMixin` |
| 张量与配置工具 | `einops==0.8.0`, `numpy==2.2.6`, `omegaconf==2.3.0`, `PyYAML==6.0.3`, `easydict==1.13`, `termcolor==3.3.0`, `scipy==1.15.3` | 配置系统支持 Python dict + `_base_` 继承 + dotlist 覆盖 |
| 数据与媒体 I/O | `lmdb==2.2.0`, `decord==0.6.0`, `av==13.1.0`, `imageio==2.37.0`, `imageio-ffmpeg==0.6.0`, `moviepy==1.0.3`, `opencv-python-headless==4.13.0.92`, `pillow==11.3.0` | 训练读 LMDB，推理写 `.mp4` + `.latents.pt` |
| 文本编码依赖 | `sentencepiece==0.2.1`, `ftfy==6.3.1`, `tokenizers==0.22.2` | 供 `umt5-xxl` 分词器使用 |

### 2.2 本地纯 CPU 缩微测试环境（已建并验证，源自 `INSTALL.md` L158-165）

- Conda 环境：`minwm-cpu`（路径 `/home/pigeon/miniconda3/envs/minwm-cpu`，`Python 3.12.16`）
- 已装核心包：`torch==2.6.0+cpu`, `diffusers==0.35.0`, `einops==0.8.2`, `omegaconf==2.3.0`, `termcolor==3.3.0`, `safetensors==0.4.5`, `easydict==1.13`, `PyYAML==6.0.3`, `numpy==2.5.5`, `pytest==9.2.0`
- 只读引用方式：通过 `/home/pigeon/miniconda3/envs/minwm-cpu/lib/python3.12/site-packages/minwm_readonly.pth` 注册 `/home/pigeon/ml-week/minwm_workspace/minWM`（保持 `./minWM/` 严格只读零写入）

### 2.3 注意力算子分发、全量调用点审计与 SDPA 回退风险

#### 2.3.0 `flash_attn` 裸导入位置与导入链审计

| 位置 | 导入语句与保护状态 | 所属支线 | `Wan2.1-1.3B` 是否可达 |
| --- | --- | --- | --- |
| [minwm/modeling/hy15/layers/attention/flash_attn_no_pad.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/hy15/layers/attention/flash_attn_no_pad.py#L394-L395)（另见 L349, L445-L446） | `from flash_attn import flash_attn_varlen_qkvpacked_func`（函数内裸导入，无 `try/except`） | `hy15` | **不可达** |
| [minwm/modeling/hy15/layers/attention/attention.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/hy15/layers/attention/attention.py#L55)（另见 L64） | `from flash_attn import flash_attn_varlen_qkvpacked_func`（位于 `try/except` 探测块内） | `hy15` | **不可达** |
| [minwm/modeling/wan21/layers/attention.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/layers/attention.py#L8-L26) | `import flash_attn_interface` / `import flash_attn`（均由 `try/except ModuleNotFoundError` 保护） | `wan21` | 可达（安全回退） |

- **隔离机制**：[minwm/modeling/__init__.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/__init__.py#L12-L35) 通过 PEP 562 `__getattr__` 按需懒加载模型子模块，解析 `Wan21*` 时不会导入任何 `hy15` 模块。
- **实测结论**（`minwm-cpu` 未安装 `flash_attn`）：全量导入 `minwm`、`minwm.modeling.wan21.*`、`minwm.engine.*` 及 5 个训练 recipe（`bi_sft` / `ar_tf` / `ar_ode` / `ar_cd` / `ar_dmd`）全部通过，且 `sys.modules` 中 `hy15` 与 `flash_attn` 加载数为 `0`。因此 `Wan2.1-1.3B` 在启动、训练、推理及 Phase 2 纯 CPU 单测中**不会触发该裸导入报错**。

#### 2.3.1 路径分工：Block-Causal 训练 vs 推理/双向路径

| 路径 / 阶段 | 源码位置 | 实际调用算子 | 是否经过 `layers/attention.py:attention()` |
| --- | --- | --- | --- |
| 因果 Teacher-Forcing 训练（Stage 1 TF / Stage 2a ODE / Stage 2b CD / DMD `kv_cache=None`） | [blocks.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L20-L36), [blocks.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L296-L311) | `torch.compile(torch.nn.attention.flex_attention, dynamic=False)` + `BlockMask` | **否**（独立走 PyTorch 原生 `FlexAttention`，不依赖 `flash-attn`） |
| 因果 KV-Cache 推理 & DMD 自滚动（`kv_cache is not None`） | [blocks.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L327), [L391](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L391), [L441](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L441) | `attention()`（FA3 → FA2 → SDPA）；块因果性由逐块（4 帧）增量写入/切片 `kv_cache` 物理保证 | **是** |
| 双向 SFT / DMD `real_score` & `fake_score` 自注意力与全部 Cross-Attention | [attention.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/attention.py#L121-L225) | `attention()`（FA3 → FA2 → SDPA） | **是** |
| 3D Causal VAE 内部注意力 / umT5-XXL 文本编码器 | [vae.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/vae.py#L260) / [t5.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/t5.py#L201-L203) | 原生 `F.scaled_dot_product_attention` / T5 手动注意力 | **否** |
| 预编译 `flash-attn` Wheel | [INSTALL.md](file:///home/pigeon/ml-week/minwm_workspace/minWM/INSTALL.md#L221-L227) | `flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl` | Colab 严禁源码编译；无匹配预编译包时显式记录回退日志 |

#### 2.3.2 `Wan2.1-1.3B` 全量 `attention()` 调用点逐一核查（共 7 处）

> 针对 [layers/attention.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/layers/attention.py#L142-L206) 的 SDPA 回退分支存在 4 处差异：（1）`window_size` 被静默忽略；（2）`softmax_scale` / `q_scale` 被静默忽略；（3）`q_lens` / `k_lens` 被禁用（仅发 warning，存在 padding 泄露风险）；（4）默认参数 `dtype=torch.bfloat16` 会对 fp32 输入静默降精度。全量 grep 核查结果如下：

| # | 调用位置 | 所属模块与场景 | 实际传参 | 4 项差异核查结论 |
| --- | --- | --- | --- | --- |
| 1 | [attention.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/attention.py#L121-L127) | `WanSelfAttention.forward`（双向 SFT / DMD Score 主干 RoPE） | `k_lens=seq_lens`, `window_size=self.window_size`（其余默认） | • `window_size` 始终为默认 `(-1, -1)`（全局，无 config 覆写），**无影响**；<br>• `softmax_scale`/`q_scale`/`causal` 均默认，**无影响**；<br>• ⚠️ **`k_lens=seq_lens` 非 None**：在定长 batch（`Wan21Adapter.denoise` 精确计算 `seq_len = F*(H//ph)*(W//pw)`，样本等长无 pad）下**无实质 padding 泄露**（仅持续触发 warning）；**但若批内存在 `seq_lens[i] < seq_len` 的变长零填充样本，SDPA 回退会产生真实 Padding 泄露！**<br>• ⚠️ 受 `dtype=bfloat16` 静默降精度影响。 |
| 2 | [attention.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/attention.py#L130) | `WanSelfAttention.forward`（双向 SFT / DMD Score PRoPE 相机支路） | `k_lens=seq_lens`, `window_size=self.window_size`（其余默认） | 同 #1：定长 batch 无实质 padding 泄露（仅触发 warning），变长 padding batch 会泄露；受 `dtype=bfloat16` 静默降精度影响。 |
| 3 | [attention.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/attention.py#L171) | `WanT2VCrossAttention.forward`（全阶段 T2V Cross-Attn） | `k_lens=context_lens`（其余默认） | `model.py:337`、`causal.py:448`、`causal.py:616` 均硬编码 `context_lens=None`（文本在 `text_embedding` 前已 zero-pad 至 `512`，与 FA2 路径一致）；**无 padding 泄露/窗口/scale 差异**；仅受 `dtype=bfloat16` 影响。 |
| 4 | [attention.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/attention.py#L204) | `WanI2VCrossAttention.forward`（I2V 分支，非 Action2V-T2V） | `k_lens=context_lens` + `(q, k_img, v_img)` | 同 #3（Action2V-T2V 支线不走此类）。 |
| 5 | [attention.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/attention.py#L225) | `WanGanCrossAttention.forward`（GAN 分类头，未启用） | 全默认参数 | 仅受 `dtype=bfloat16` 影响。 |
| 6 | [blocks.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L391) | `CausalWanSelfAttention.forward`（**KV-Cache 推理 / DMD 自滚动**，RoPE 主干） | `_attn(roped_q, k_win, v_win)`（全默认参数，`causal=False`） | 虽然 `Lq != Lk`，但**未传 `causal=True`**（块内全双向，块间因果由 `kv_cache` 历史窗口切片 `k_win = kv_cache["k"][:, win_start:le]` 物理保证），无 `window_size`/`k_lens`/`scale` 差异；⚠️ **受 `dtype=bfloat16` 静默降精度影响**。 |
| 7 | [blocks.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/minwm/modeling/wan21/blocks.py#L441) | `CausalWanSelfAttention.forward`（**KV-Cache 推理 / DMD 自滚动**，PRoPE 支路） | `_attn(q_p, pk_win, pv_win)`（全默认参数，`causal=False`） | 同 #6：无 `window_size`/`k_lens`/`causal` 差异；⚠️ **受 `dtype=bfloat16` 静默降精度影响**。 |

#### 2.3.3 Colab SDPA 回退与 Phase 2 纯 CPU 单测护栏

1. **Colab 无 `flash-attn` 回退至 SDPA 的实机影响**：
   - **4 步 DMD 推理（`CausalWan21Model` + KV Cache）与因果 TF 训练（`FlexAttention`）**：在 `bfloat16` + 定长输入下，**不存在** `window_size` / `softmax_scale` / `q_scale` / `causal` / `k_lens` 语义破坏（但仍存在 FA2 与 PyTorch SDPA 底层 kernel 的微小浮点累积差异，需在 Colab Profiling/Sanity 中明文记录激活后端）。
   - **双向 SFT / DMD Score 网络（`Wan21Model`）**：在当前标准定长 batch 下无实质 padding 泄露，但会因 `k_lens=seq_lens` 触发 warning；**严禁在无 `flash-attn` 时对 `Wan21Model` 喂入批内变长 padding 样本**，否则 SDPA 会静默忽略 `k_lens` 导致 Padding 泄露。
2. **Phase 2 纯 CPU 单测如何避免 `dtype=torch.bfloat16` 静默降精度**（严格不修改 `./minWM/`、不 Mock 核心算子）：
   - 问题根因：纯 CPU 单测若以 `fp32` 对比“无缓存全序列（走 `flex_attention`，保持 `fp32`）”与“KV Cache 增量前向（走 `attention()`，被默认 `dtype=torch.bfloat16` 静默截断为 `bf16`）”，会引入 $10^{-2}$ 级跨精度误差。
   - **规避方案**：在 `repro_work/tests/conftest.py` 中提供显式测试 fixture，通过 `monkeypatch` 为 `minwm.modeling.wan21.layers.attention.attention`（及 `attention.py` 中的已绑定引用）套一层**薄参数透传封装**——当调用方未显式传 `dtype` 且输入 `q.dtype == torch.float32` 时，显式传入 `dtype=torch.float32` 给**原始真实 `attention()` 函数**（不替换 SDPA 数学实现，不修改 `./minWM/`），使 `fp32` 单测全链路严格保持 `fp32`（从而可将因果性/缓存等价性断言收紧至 `fp32` 精度）；同时单独保留一条原生 `bfloat16` 校验用例，显式验证并记录真实部署精度下的误差上界。

---

## 3. Wan2.1-1.3B 权重与路径契约

> **Colab 铁律**：所有权重必须下载到 Colab 临时磁盘（`/content/checkpoints`），严禁写入 Google Drive。

| 角色 | HuggingFace 来源 | 配置默认相对路径 | 关键文件 |
| --- | --- | --- | --- |
| Base 模型 | `Wan-AI/Wan2.1-T2V-1.3B` | `./ckpts/Wan2.1-T2V-1.3B`（ODE 工具另需软链 `wan_models/Wan2.1-T2V-1.3B`） | `config.json`, `diffusion_pytorch_model.safetensors`, `Wan2.1_VAE.pth`, `models_t5_umt5-xxl-enc-bf16.pth`, `google/umt5-xxl/*` |
| Stage 0 双向 SFT | `MIN-Lab/minWM` (`Wan21/Action2V/bidirectional`) | `./ckpts/Wan21/Action2V/stage0_bi_sft/model.pt` | 另有 `model_v2.pt`（重训数据版） |
| Stage 1 因果 TF | `MIN-Lab/minWM` (`Wan21/Action2V/ar_diffusion_tf`) | `./ckpts/Wan21/Action2V/stage1_ar_tf/model.pt` | `model.pt` |
| Stage 2a 因果 ODE | `MIN-Lab/minWM` (`Wan21/Action2V/causal_ode`) | `./ckpts/Wan21/Action2V/stage2_ar_ode/model.pt` | 注意 README 文档导出路径写 `stage2a_ar_ode/` 而 config 写 `stage2_ar_ode/` |
| Stage 2b 因果 CD | `MIN-Lab/minWM` (`Wan21/Action2V/causal_cd`) | `./ckpts/Wan21/Action2V/stage2_ar_cd/model.pt` | `model.pt` |
| Stage 3 4 步 DMD | `MIN-Lab/minWM` (`Wan21/Action2V/dmd`) | `./ckpts/Wan21/Action2V/stage3_ar_dmd/model.pt` | 推理使用 EMA 权重（`prefer_ema=True`） |

---

## 4. 全链路入口索引（Wan2.1-1.3B Action2V）

### 4.1 数据与相机位姿预处理

| 任务 | 入口脚本 | 核心内部模块 | 输入 → 输出 |
| --- | --- | --- | --- |
| 视频 VAE 编码 + 轨迹合成 → LMDB | [build_worldplaygen_lmdb.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/tools/data/wan21/build_worldplaygen_lmdb.py) | `minwm.modeling.wan21.vae._video_vae`, `minwm.data.preprocessing.trajectory.generate_camera_trajectory_local` | 77 帧 480×832 `.mp4` + `preencode_input.json` (`caption`, `pose_str`) → LMDB (`latents (N,20,16,60,104) fp16`, `prompts`, `intrinsics (N,4) fp32`, `poses (N,20,7) fp32 w2c`) |
| LMDB 轨迹与画面一致性校验 | [check_dataset_bev.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/tools/data/wan21/check_dataset_bev.py) | `minwm.data.datasets.lmdb.CameraLatentLMDBDataset`, `Wan21VAE` | LMDB → `[RGB \| BEV]` 校验视频 + 尺度分布直方图（`--scale_plot` 可纯 CPU 运行） |
| Stage 2a ODE 6 点轨迹采样 | [get_causal_ode_data_prope.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/tools/data/wan21/ode/get_causal_ode_data_prope.py) | `tools/data/wan21/ode/wan_utils/wan_wrapper.py` | SFT LMDB + 冻结 TF 权重（48 步 CFG=6.0）→ 每 clip `{idx:05d}.pt`（`latents (1,6,20,16,60,104)`） |
| Stage 2a ODE `.pt` 合并为 LMDB | [build_ode_prope_lmdb.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/tools/data/wan21/ode/wan_utils/build_ode_prope_lmdb.py) | 纯 CPU 单进程脚本 | `ode_latents/*.pt` → `ode_lmdb/`（`CameraODERegressionLMDBDataset` 读取） |

### 4.2 各阶段训练与蒸馏（统一入口 `tools/train_mwm.py`）

所有训练均通过 [train_mwm.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/tools/train_mwm.py) 启动（`torchrun --nproc_per_node=N tools/train_mwm.py --config-file <CFG> [dotlist overrides]`），采用 FSDP2 DCP 分片保存。

| 阶段 | 配置文件 | 模型 / Recipe / Loss | 数据源 | 权重初始化与关键超参 |
| --- | --- | --- | --- | --- |
| Phase 1 双向 SFT | [stage0_bi_sft.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/configs/wan21/action2v/train/stage0_bi_sft.py) | `Wan21Model(use_prope=True)` / `BiSFTRecipe` / `FlowMatchingLoss` | `CameraLatentLMDBDataset` (`data/`) | Base 非严格加载（`prope_o` 零初始化）；`lr=2e-6`, `betas=(0.0,0.999)`, `shift=5.0`, `sigma_min=0.0`, `extra_one_step=True` |
| Phase 2 Stage 1 因果 TF | [stage1_ar_tf.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/configs/wan21/action2v/train/stage1_ar_tf.py) | `CausalWan21Model(num_frame_per_block=4, local_attn_size=20)` / `ARTFRecipe` / `FlowMatchingLoss` | 同上 `data/` | `checkpoint.pretrained` = SFT `.pt`；双倍序列 `[clean \| noisy]` Teacher Forcing |
| Phase 2 Stage 2a 因果 ODE | [stage2_ar_ode.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/configs/wan21/action2v/train/stage2_ar_ode.py) | `CausalWan21Model` / `ARODERecipe` / `ODERegressionLoss` | `CameraODERegressionLMDBDataset` (`ode_lmdb/`) | `checkpoint.pretrained` = TF `.pt`；`betas=(0.9,0.999)`，4 锚点 `[1000,750,500,250]` `x0` 回归 |
| Phase 2 Stage 2b 因果 CD | [stage2_ar_cd.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/configs/wan21/action2v/train/stage2_ar_cd.py) | `CausalWan21Model` × 3（student/teacher/ema） / `ARCDRecipe` | `data/` | 3 份均由 TF `.pt` 在 step 0 复制初始化；`guidance_scale=3.0`, `discrete_cd_n=50`, `ema_decay=0.99` |
| Phase 2 Stage 3 非对称 DMD | [stage3_ar_dmd.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/configs/wan21/action2v/train/stage3_ar_dmd.py) | 4 份 1.3B：`generator` + `generator_ema`（因果），`real_score` + `fake_score`（双向） / `ARDMDRecipe` | `data/`（仅取 latent shape、prompt、相机） | `generator`/`ema` ← ODE 或 CD `.pt`；`real`/`fake_score` ← SFT `.pt`；`gen_lr=2e-6`, `critic_lr=4e-7`, `dfake_gen_update_ratio=5`, `self_rollout_use_prope_cache=True` |

### 4.3 权重导出与 4 步交互推理

| 任务 | 入口脚本 | 配置文件 / 关键参数 | 说明 |
| --- | --- | --- | --- |
| DCP 分片导出单文件 `.pt` | [export_checkpoint.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/tools/export_checkpoint.py) | `--checkpoint <dcp_dir> --output <out.pt> --model-key <key>` | SFT/TF/ODE/CD 用默认 `--model-key model`；**DMD 必须用 `--model-key aux/generator_ema`** |
| **4 步 DMD 交互推理（主目标）** | [infer_mwm.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/tools/infer_mwm.py) | [stage3_ar_dmd.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/configs/wan21/action2v/infer/stage3_ar_dmd.py) | `ARGenerationLoop` + `CMSolver([1000,750,500,250])` + `guidance_scale=1.0` + `prefer_ema=True`；输出 `{id}.mp4` + `{id}.latents.pt` + `manifest.json` |
| 其他阶段推理 | [infer_mwm.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/tools/infer_mwm.py) | `configs/wan21/action2v/infer/{stage0_bi_sft, stage1_ar_tf, stage2_ar_ode, stage2_ar_cd}.py` | SFT 为 `BidirectionalGenerationLoop` + 50 步 `UniPCSolver`（CFG=8.0）；TF 为 `ARGenerationLoop` + 50 步 `UniPCSolver`（CFG=3.0）；ODE/CD 为 4 步 `CMSolver` |
| 按键轨迹可视化叠加 | [overlay_from_manifest.py](file:///home/pigeon/ml-week/minwm_workspace/minWM/demos/overlay_from_manifest.py) | `--input-dir <out_dir> --output <video.mp4>` | 读取 `manifest.json` 渲染 WASD/IJKL 按键指示（需系统 `ffmpeg`/`ffprobe`） |
