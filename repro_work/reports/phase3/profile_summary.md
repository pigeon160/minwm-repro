# Wan2.1-1.3B Action2V 硬件级 Profiling 汇总报告

- **采样时间 (UTC)**：`2026-12-18T10:00:58.393555+00:00`
- **运行模式**：`all`（`dry_run_cpu=False`）
- **硬件**：`NVIDIA A100-SXM4-80GB`（显存 `79.25 GiB`，SM `[8, 0]`）
- **环境**：Python `3.13.18` / PyTorch `2.14.1+cu130` / CUDA `13.0`
- **注意力后端**：`sdpa_fallback`（FA2=`False`, FA3=`False`, FlexAttn=`True`）

## 一、推理阶段耗时与双口径 TTFT / 稳态 FPS

- **文本编码模式**：`cpu_offload_on_demand`

| 指标 | 实测值 | 说明 |
| --- | --- | --- |
| **TTFT（仅首块 4 步去噪，不含 VAE）** | **`7.0753 s`** | 直接对齐论文 Table 1（单卡 A800 参考 `1.137 s`） |
| **TTFT（首块去噪 + cache refresh）** | `7.3527 s` | 含首块 `t=0` 第 5 次 DiT 前向 |
| **TTFT（端到端首块出帧）** | **`19.7671 s`** | 文本编码 + KV Cache 预分配 + 首块去噪 + 首块 4 帧 VAE 解码 |
| **稳态生成 FPS（仅 DiT）** | **`6.719 fps`** | 稳态单块耗时 `2381.418 ms`（16 像素帧/块） |
| **稳态生成 FPS（含全序列 VAE）** | `3.885 fps` | 含 77 帧总 DiT + 全序列 VAE 解码 |

### 1.1 阶段耗时与显存账单

| 阶段 | 耗时 (ms) | 峰值 / 增量显存 (GiB) |
| --- | --- | --- |
| `umt5-xxl` 文本编码 | `11742.09` | 峰值 `13.839` |
| 双套 KV Cache 预分配 | `49.151` | 增量 `10.7996` |
| DiT 全块去噪 + 刷新 | `16878.378` | 峰值 `14.164` |
| 3D VAE 首块 (4f) 解码 | `900.53` | — |
| 3D VAE 全序列 (20f) 解码 | `2941.873` | 峰值 `7.115` |
| **端到端总耗时** | **`31611.492`** | — |

### 1.2 DiT 模块耗时占比（Hook 统计）

| 模块 | 累计耗时 (ms) | 调用次数 | 单次均值 (ms) | 占比 (%) |
| --- | --- | --- | --- | --- |
| `self_attn` | `12039.957` | `750` | `16.0533` | **`88.1%`** |
| `cross_attn` | `504.118` | `750` | `0.6722` | **`3.69%`** |
| `ffn` | `1122.539` | `750` | `1.4967` | **`8.21%`** |

### 1.3 单块 Top-15 算子热点（`torch.profiler` 轻量汇总）

| # | 算子名 | 调用次数 | Self CUDA (ms) | Self CPU (ms) | 占比 (%) |
| --- | --- | --- | --- | --- | --- |
| 1 | `aten::_flash_attention_forward` | `360` | `632.48` | `7.703` | `22.86%` |
| 2 | `void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<128, 128, 64, 4, false, false, cutlass::bfloat16_t, Flash_k` | `360` | `632.48` | `0.0` | `22.86%` |
| 3 | `aten::addmm` | `1104` | `273.535` | `40.259` | `9.89%` |
| 4 | `ampere_bf16_s16816gemm_bf16_128x256_ldg8_relu_f2f_stages_64x3_tn` | `960` | `190.113` | `0.0` | `6.87%` |
| 5 | `aten::copy_` | `4734` | `131.286` | `43.901` | `4.74%` |
| 6 | `aten::bmm` | `840` | `87.602` | `61.493` | `3.17%` |
| 7 | `ampere_bf16_s16816gemm_bf16_256x128_ldg8_relu_f2f_stages_32x3_tn` | `120` | `82.836` | `0.0` | `2.99%` |
| 8 | `aten::mul` | `1949` | `79.398` | `25.808` | `2.87%` |
| 9 | `aten::cat` | `1232` | `67.958` | `28.261` | `2.46%` |
| 10 | `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_32x1_tn_align2>(cutlass_80_wmma_tensorop_bf16` | `360` | `61.621` | `0.0` | `2.23%` |
| 11 | `Memcpy DtoD (Device -> Device)` | `736` | `48.209` | `0.0` | `1.74%` |
| 12 | `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::T` | `1820` | `46.811` | `0.0` | `1.69%` |
| 13 | `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<c10::BFloat16, ` | `850` | `38.908` | `0.0` | `1.41%` |
| 14 | `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}:` | `972` | `38.894` | `0.0` | `1.41%` |
| 15 | `aten::add` | `1455` | `30.15` | `21.586` | `1.09%` |

### 1.4 长度扩展曲线（`--frame-sweep`）

| Latent 帧 | 像素帧 | 触发驱逐 (>20) | 状态 | KV 增量 (GiB) | 峰值显存 (GiB) | 总 DiT (ms) | 单帧延迟 (ms/lat) | 稳态 FPS (DiT) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `8` | `29` | `False` | `ok` | `10.7996` | `14.159` | `3190.919` | `398.865` | `8.981` |
| `12` | `45` | `False` | `ok` | `10.7996` | `14.161` | `5362.69` | `446.891` | `8.094` |
| `20` | `77` | `False` | `ok` | `10.7996` | `14.164` | `16878.378` | `843.919` | `6.719` |
| `28` | `109` | `True` | `ok` | `10.7996` | `14.167` | `16824.078` | `600.86` | `6.228` |

## 二、训练性能与显存账单（Stage 1 因果 TF + `gradient_checkpointing=True`）

| 配置 | 分辨率 / 帧数 | 状态 | Step 0 总耗时 (ms, 含编译) | 稳态 Forward (ms) | 稳态 Backward (ms) | 稳态 Optim (ms) | 稳态总耗时 (ms) | 峰值显存 (GiB) | 吞吐 (pixel frames/s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `overfit_256x448_12f` | `256×448 / 12f` | `ok` | `27996.656` | `414.54` | `1308.867` | `57.045` | **`1780.452`** | **`13.896`** | `25.274` |
| `fullres_480x832_20f` | `480×832 / 20f` | `ok` | `38298.433` | `4578.474` | `18465.345` | `57.412` | **`23101.231`** | **`23.098`** | `3.333` |

