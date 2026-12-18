#!/usr/bin/env bash
set -euo pipefail

# Phase 5 评测脚手架 SHA-256 哈希锁工具
# 用法:
#   bash repro_work/eval/lock_harness.sh --write   # 生成/更新 repro_work/eval/harness.sha256
#   bash repro_work/eval/lock_harness.sh --verify  # 校验全部锁定文件哈希是否与清单一致

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MANIFEST_PATH="${SCRIPT_DIR}/harness.sha256"

LOCKED_FILES=(
  "repro_work/eval/eval_suite.json"
  "repro_work/eval/metrics.py"
  "repro_work/eval/run_eval.py"
  "repro_work/eval/lock_harness.sh"
  "repro_work/colab/video_io.py"
)

usage() {
  cat <<'EOF'
用法: bash repro_work/eval/lock_harness.sh [--write | --verify]

选项:
  --write   计算并写入 repro_work/eval/harness.sha256 哈希锁清单
  --verify  依据 repro_work/eval/harness.sha256 严格校验所有锁定文件（任一不匹配则返回非 0）
EOF
}

if [[ $# -ne 1 ]]; then
  usage >&2
  exit 2
fi

MODE="$1"
cd "${WORKSPACE_ROOT}"

case "${MODE}" in
  --write)
    for rel in "${LOCKED_FILES[@]}"; do
      if [[ ! -f "${rel}" ]]; then
        echo "[ERROR] 缺少待锁定文件: ${rel}" >&2
        exit 1
      fi
    done
    sha256sum "${LOCKED_FILES[@]}" > "${MANIFEST_PATH}"
    echo "[OK] 已生成 Phase 5 评测锁文件: ${MANIFEST_PATH}"
    cat "${MANIFEST_PATH}"
    ;;
  --verify)
    if [[ ! -f "${MANIFEST_PATH}" ]]; then
      echo "[ERROR] 锁文件不存在: ${MANIFEST_PATH}（请先执行 --write）" >&2
      exit 1
    fi
    sha256sum -c "${MANIFEST_PATH}"
    echo "[OK] Phase 5 评测脚手架哈希校验全部通过。"
    ;;
  *)
    echo "[ERROR] 未知参数: ${MODE}" >&2
    usage >&2
    exit 2
    ;;
esac
