#!/usr/bin/env bash
# ==============================================================================
# minWM (Wan2.1-1.3B) Colab L4 / A100 一键环境初始化脚本
#
# 硬红线约束:
#   1. 严禁修改 ./minWM/ 或向其写入任何未追踪文件（通过 site-packages .pth 引用，不执行 pip install -e）。
#   2. 权重目录强制落在 Colab 临时盘 (/content/checkpoints)，严禁写入 Google Drive。
#   3. 严禁源码编译 flash-attn；仅安装精确匹配的预编译 .whl，无匹配时显式回退至 PyTorch 原生 SDPA / FlexAttention 并写日志。
#   4. 禁止静默降级（如驱动过旧导致 CPU 回退、不支持 bf16 等均显式报错退出）。
#   5. 支持产物（日志/环境探针）同步至 Google Drive，并提供 --auto-unassign 自动释放 Colab 实例。
# ==============================================================================

set -euo pipefail

# ----------------------------- 默认参数 ---------------------------------------
MINWM_DIR="/content/minwm_workspace/minWM"
CKPT_DIR="/content/checkpoints"
LOCAL_OUT_DIR="/content/repro_outputs/setup"
DRIVE_OUT_DIR=""
MODE="infer"               # infer | train
SKIP_FLASH_ATTN=false
AUTO_UNASSIGN=false
EXPECT_COMMIT="2a54f4da5ffc9676c02bb61aa1a2cb22a52a84ff"

usage() {
  cat <<EOF
用法: bash setup_colab.sh [选项]

选项:
  --minwm-dir <path>      上游只读 minWM 仓库路径 (默认: ${MINWM_DIR})
  --ckpt-dir <path>       Colab 临时盘权重目录，严禁指向 Drive (默认: ${CKPT_DIR})
  --local-out <path>      本地日志与探针输出目录 (默认: ${LOCAL_OUT_DIR})
  --drive-out <path>      可选 Google Drive 轻量产物同步目录 (如 /content/drive/MyDrive/minwm_repro)
  --mode <infer|train>    安装依赖子集: infer (精简推理) 或 train (含 lmdb/wandb) (默认: ${MODE})
  --skip-flash-attn       跳过 flash-attn 预编译包尝试，直接使用 PyTorch 原生 SDPA / FlexAttention
  --auto-unassign         脚本结束时自动调用 google.colab.runtime.unassign() 释放 GPU 实例
  -h, --help              显示此帮助信息
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --minwm-dir)      MINWM_DIR="$2"; shift 2 ;;
    --ckpt-dir)       CKPT_DIR="$2"; shift 2 ;;
    --local-out)      LOCAL_OUT_DIR="$2"; shift 2 ;;
    --drive-out)      DRIVE_OUT_DIR="$2"; shift 2 ;;
    --mode)           MODE="$2"; shift 2 ;;
    --skip-flash-attn) SKIP_FLASH_ATTN=true; shift ;;
    --auto-unassign)  AUTO_UNASSIGN=true; shift ;;
    -h|--help)        usage; exit 0 ;;
    *)                echo "[ERROR] 未知参数: $1" >&2; usage; exit 2 ;;
  esac
done

mkdir -p "${LOCAL_OUT_DIR}"
LOG_FILE="${LOCAL_OUT_DIR}/setup_colab.log"
PROBE_JSON="${LOCAL_OUT_DIR}/env_probe.json"

# 同时输出到控制台与日志文件
exec > >(tee -a "${LOG_FILE}") 2>&1

sync_to_drive() {
  if [[ -n "${DRIVE_OUT_DIR}" ]]; then
    echo "[INFO] 同步轻量日志与探针至 Drive: ${DRIVE_OUT_DIR}/setup/"
    mkdir -p "${DRIVE_OUT_DIR}/setup"
    cp -f "${LOG_FILE}" "${DRIVE_OUT_DIR}/setup/" || true
    [[ -f "${PROBE_JSON}" ]] && cp -f "${PROBE_JSON}" "${DRIVE_OUT_DIR}/setup/" || true
  fi
}

cleanup() {
  local exit_code=$?
  sync_to_drive
  if [[ "${AUTO_UNASSIGN}" == "true" ]]; then
    echo "[INFO] --auto-unassign 已启用，正在释放 Colab 运行时..."
    python3 -c "from google.colab import runtime; runtime.unassign()" || \
      echo "[WARN] runtime.unassign() 调用失败（可能不在 Colab 环境中）。"
  fi
  exit "${exit_code}"
}
trap cleanup EXIT

echo "=============================================================================="
echo "[INFO] minWM (Wan2.1-1.3B) Colab 环境初始化开始 — $(date -Iseconds)"
echo "[INFO] MODE=${MODE} | MINWM_DIR=${MINWM_DIR} | CKPT_DIR=${CKPT_DIR}"
echo "=============================================================================="

# ----------------------------- 1. 路径红线校验 --------------------------------
if [[ "${CKPT_DIR}" == *"/drive/"* || "${CKPT_DIR}" == *"/MyDrive/"* ]]; then
  echo "[ERROR] 违反 Colab 铁律：权重目录 CKPT_DIR (${CKPT_DIR}) 严禁指向 Google Drive！"
  exit 1
fi
mkdir -p "${CKPT_DIR}"

if [[ ! -d "${MINWM_DIR}/minwm" ]]; then
  echo "[ERROR] 未在 ${MINWM_DIR} 找到上游 minwm 包，请先克隆 https://github.com/shengshu-ai/minWM。"
  exit 1
fi

ACTUAL_COMMIT=$(git -C "${MINWM_DIR}" rev-parse HEAD 2>/dev/null || echo "unknown")
echo "[INFO] 上游 minWM commit: ${ACTUAL_COMMIT}"
if [[ "${ACTUAL_COMMIT}" != "${EXPECT_COMMIT}" ]]; then
  echo "[WARN] 上游 commit (${ACTUAL_COMMIT}) 与冻结基线 (${EXPECT_COMMIT}) 不一致，请确认版本差异！"
fi

# ----------------------------- 2. GPU / 驱动 / PyTorch 检测 -------------------
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[ERROR] 未检测到 nvidia-smi。本脚本仅用于 Colab GPU (L4 / A100) 运行时，拒绝静默回退至 CPU。"
  exit 1
fi

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -n 1)
DRIVER_VER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)
echo "[INFO] 检测到 GPU: ${GPU_NAME} (${GPU_MEM}) | Driver: ${DRIVER_VER}"

if [[ "${GPU_NAME}" != *"L4"* && "${GPU_NAME}" != *"A100"* ]]; then
  echo "[WARN] 当前 GPU (${GPU_NAME}) 非预设目标卡型 (L4 / A100)，请留意显存与架构 (sm_80/sm_89) 差异。"
fi

# 读取现有 Python / PyTorch / CUDA / ABI 元信息
read -r PY_VER PY_TAG TORCH_VER TORCH_MM CUDA_VER CUDA_MAJ CXX11_ABI < <(
python3 - <<'PY'
import sys, torch
py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
t_ver = torch.__version__
t_mm = ".".join(t_ver.split("+")[0].split(".")[:2])
c_ver = torch.version.cuda or "none"
c_maj = f"cu{c_ver.split('.')[0]}" if c_ver != "none" else "nocuda"
abi = "TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE"
print(py_ver, py_tag, t_ver, t_mm, c_ver, c_maj, abi)
PY
)

echo "[INFO] Python=${PY_VER} (${PY_TAG}) | PyTorch=${TORCH_VER} (MM=${TORCH_MM}) | CUDA=${CUDA_VER} (${CUDA_MAJ}) | CXX11_ABI=${CXX11_ABI}"

# 硬校验：拒绝静默 CPU 回退与不支持 bf16 的卡
python3 - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    print("[ERROR] torch.cuda.is_available() 为 False（常见原因：驱动与 CUDA wheel 不匹配），拒绝静默降级至 CPU！", file=sys.stderr)
    sys.exit(1)
if not torch.cuda.is_bf16_supported():
    print("[ERROR] 当前 GPU 不支持 bfloat16，Wan2.1-1.3B 复现要求原生 bf16 支持，终止初始化！", file=sys.stderr)
    sys.exit(1)
cap = torch.cuda.get_device_capability(0)
print(f"[INFO] CUDA 可用性校验通过: compute capability = sm_{cap[0]}{cap[1]}, bf16 = True")
PY

# ----------------------------- 3. 安装 Python 依赖（不覆写 Colab 预装 torch）--
echo "[INFO] 安装 Wan2.1-1.3B 所需 Python 依赖（保留 Colab 预装 torch/torchvision 以避免驱动冲突）..."
COMMON_PKGS=(
  "diffusers==0.35.0"
  "transformers==4.56.0"
  "accelerate==1.13.0"
  "safetensors==0.4.5"
  "huggingface-hub==0.34.0"
  "einops==0.8.0"
  "omegaconf==2.3.0"
  "easydict==1.13"
  "termcolor==3.3.0"
  "loguru==0.7.3"
  "ftfy==6.3.1"
  "sentencepiece==0.2.1"
  "imageio==2.37.0"
  "imageio-ffmpeg==0.6.0"
  "av==13.1.0"
  "decord==0.6.0"
  "opencv-python-headless==4.13.0.92"
)

TRAIN_PKGS=(
  "lmdb==2.2.0"
  "wandb==0.25.1"
  "peft==0.17.0"
  "scipy==1.15.3"
)

pip install --quiet --upgrade pip
pip install --quiet "${COMMON_PKGS[@]}"
if [[ "${MODE}" == "train" ]]; then
  pip install --quiet "${TRAIN_PKGS[@]}"
fi

# ----------------------------- 4. 非侵入式注册 minwm 包 -----------------------
# 严禁在 ./minWM/ 运行 `pip install -e .`（会写入 minwm.egg-info 污染只读仓库）
SITE_PKG=$(python3 -c "import site; print(site.getsitepackages()[0])")
PTH_FILE="${SITE_PKG}/minwm_readonly.pth"
echo "${MINWM_DIR}" > "${PTH_FILE}"
echo "[INFO] 已通过 ${PTH_FILE} 注册只读路径 ${MINWM_DIR}（未写入 ./minWM/ 任何文件）。"

# ----------------------------- 5. FlashAttention 预编译安装或显式回退 ---------
ATTN_BACKEND="unknown"
FA_INSTALL_STATUS="skipped"

if [[ "${SKIP_FLASH_ATTN}" == "true" ]]; then
  echo "[WARN] 用户指定 --skip-flash-attn：跳过 flash-attn 安装，将显式回退至 PyTorch 原生 SDPA / FlexAttention。"
  ATTN_BACKEND="sdpa_and_flex_fallback"
  FA_INSTALL_STATUS="skipped_by_flag"
else
  # 仅允许精确匹配的预编译 wheel，严禁触发源码编译！
  FA_VER="2.8.3"
  WHEEL_NAME="flash_attn-${FA_VER}%2B${CUDA_MAJ}torch${TORCH_MM}cxx11abi${CXX11_ABI}-${PY_TAG}-${PY_TAG}-linux_x86_64.whl"
  WHEEL_URL="https://github.com/Dao-AILab/flash-attention/releases/download/v${FA_VER}/${WHEEL_NAME}"

  echo "[INFO] 尝试探测匹配当前环境的 flash-attn 预编译 wheel（严禁源码编译）:"
  echo "       ${WHEEL_URL}"

  if curl -fsI --max-time 15 "${WHEEL_URL}" >/dev/null 2>&1; then
    echo "[INFO] 命中官方预编译 wheel，使用 --only-binary=:all: 安装..."
    if pip install --quiet --no-deps --only-binary=:all: "${WHEEL_URL}"; then
      ATTN_BACKEND="flash_attn_2"
      FA_INSTALL_STATUS="prebuilt_wheel_installed"
      echo "[INFO] flash-attn 预编译 wheel 安装成功。"
    else
      echo "[WARN] flash-attn 预编译 wheel 安装失败（拒绝源码编译），显式回退至 PyTorch 原生 SDPA / FlexAttention。"
      ATTN_BACKEND="sdpa_and_flex_fallback"
      FA_INSTALL_STATUS="wheel_install_failed_fallback"
    fi
  else
    echo "[WARN] 未找到匹配 (${PY_TAG}, torch${TORCH_MM}, ${CUDA_MAJ}, abi=${CXX11_ABI}) 的 flash-attn 预编译 wheel。"
    echo "[WARN] 遵守 Colab 铁律（严禁源码编译 flash-attn），显式回退至:"
    echo "       - 双向 / KV-Cache 推理注意力: PyTorch 原生 F.scaled_dot_product_attention (SDPA)"
    echo "       - 因果 Teacher-Forcing 训练注意力: PyTorch 原生 torch.compile(flex_attention)"
    echo "[WARN] SDPA 回退已知边界（Wan2.1-1.3B 审计结论）:"
    echo "       1) hy15 的 flash_attn 裸导入已被 __getattr__ 懒加载隔离，Wan2.1-1.3B 不会触发 ImportError；"
    echo "       2) 4 步 DMD 推理与因果训练无 window_size/scale/causal 语义破坏；"
    echo "       3) 双向 Wan21Model (SFT / DMD Score) 传入了 k_lens=seq_lens，SDPA 会禁用 padding mask："
    echo "          标准定长 batch 无实质泄露（仅发 warning），但严禁喂入批内变长零填充样本！"
    ATTN_BACKEND="sdpa_and_flex_fallback"
    FA_INSTALL_STATUS="no_matching_wheel_fallback"
  fi
fi

# ----------------------------- 6. 全量环境探针与自检 --------------------------
echo "[INFO] 运行环境自检并生成 ${PROBE_JSON}..."
python3 - "${PROBE_JSON}" "${ATTN_BACKEND}" "${FA_INSTALL_STATUS}" "${ACTUAL_COMMIT}" "${CKPT_DIR}" <<'PY'
import json, os, sys, platform
import torch

out_json, expected_backend, fa_status, commit_hash, ckpt_dir = sys.argv[1:6]

import minwm
from minwm.modeling.wan21.layers.attention import (
    FLASH_ATTN_2_AVAILABLE,
    FLASH_ATTN_3_AVAILABLE,
)
try:
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask
    flex_avail = True
except Exception:
    flex_avail = False

actual_backend = (
    "flash_attn_3" if FLASH_ATTN_3_AVAILABLE else
    ("flash_attn_2" if FLASH_ATTN_2_AVAILABLE else "sdpa_fallback")
)

probe = {
    "python_version": platform.python_version(),
    "torch_version": torch.__version__,
    "cuda_version": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "bf16_supported": torch.cuda.is_bf16_supported(),
    "gpu_name": torch.cuda.get_device_name(0),
    "gpu_capability": list(torch.cuda.get_device_capability(0)),
    "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
    "minwm_file": minwm.__file__,
    "minwm_commit": commit_hash,
    "ckpt_dir": ckpt_dir,
    "flash_attn_install_status": fa_status,
    "flash_attn_2_available": FLASH_ATTN_2_AVAILABLE,
    "flash_attn_3_available": FLASH_ATTN_3_AVAILABLE,
    "flex_attention_available": flex_avail,
    "active_wan_attention_backend": actual_backend,
    "expected_backend_note": expected_backend,
}

with open(out_json, "w", encoding="utf-8") as f:
    json.dump(probe, f, indent=2, ensure_ascii=False)

print(json.dumps(probe, indent=2, ensure_ascii=False))
if not flex_avail:
    print("[ERROR] PyTorch FlexAttention 不可用，因果 Teacher-Forcing 训练将无法运行！", file=sys.stderr)
    sys.exit(1)
PY

echo "[INFO] 环境初始化与自检全部完成。"
echo "[INFO] 提示：后续推理/训练请确保权重下载至 ${CKPT_DIR}，并使用 --output-dir 或同步脚本将轻量产出保存至 Google Drive。"
