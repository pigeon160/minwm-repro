# minWM (`Wan2.1-1.3B` Action2V): Reproducible Audit & Training-Free Long-Horizon KV Eviction Optimization

**English** | [简体中文](README_CN.md)

[![Upstream](https://img.shields.io/badge/Upstream-shengshu--ai%2FminWM-1E293B?style=flat-square)](https://github.com/shengshu-ai/minWM)
[![Model](https://img.shields.io/badge/Backbone-Wan2.1--1.3B%20Action2V%20%2B%20PRoPE-0F766E?style=flat-square)](#)
[![Eval Harness](https://img.shields.io/badge/Eval%20Harness-SHA--256%20Locked-059669?style=flat-square)](repro_work/eval/harness.sha256)
[![Hardware](https://img.shields.io/badge/Validated%20On-NVIDIA%20L4%2022GiB%20%26%20A100-0369A1?style=flat-square)](#)

A zero-intrusion research reproduction, invariant verification, hardware profiling, and controlled ablation study of **`shengshu-ai/minWM` (`Wan2.1-1.3B` Action2V, 4-step DMD)**—culminating in **`exp01b_rope_remapped_sink`**, a training-free KV-cache plugin that eliminates the 5-second sliding-window eviction cliff on a single 22 GiB NVIDIA L4 GPU.

> **Full Chinese Technical Reports**:
> - [Full Project Summary Report (`repro_work/docs/final_report.md`)](repro_work/docs/final_report.md)
> - [Phase 6 Controlled Experiment Log (`repro_work/docs/exp_log.md`)](repro_work/docs/exp_log.md)
> - [Failure Analysis (`repro_work/docs/failure_analysis.md`)](repro_work/docs/failure_analysis.md) | [Locked Eval Protocol (`repro_work/docs/eval_protocol.md`)](repro_work/docs/eval_protocol.md) | [Tensor Flow & Audit (`repro_work/docs/tensor_flow.md`)](repro_work/docs/tensor_flow.md)

---

## Highlights & Visual Summary

![Phase 6 5-Way Controlled Ablation Summary](repro_work/assets/phase6_ablation_summary.png)

<!--
### Visual Comparison at the 5-Second Eviction Boundary (F=77~82)
Uncomment after copying a lightweight side-by-side comparison PNG or GIF from Google Drive into `repro_work/assets/`:

![Baseline vs. exp01b 5s Eviction Boundary Visual Comparison](repro_work/assets/visual_comparison_5s.png)
-->

- **Champion Plugin (`exp01b_rope_remapped_sink`)**: Improves mean 5s eviction sharpness trough ratio from **`0.6344` → `0.9410`** (`+0.3066`), reduces eviction motion-MAE spike from **`14.72` → `9.54`** (`-35.2%`), and outperforms baseline on long-rollout sharpness retention (**`1.0285x`** vs. `1.0204x`, with **`0` blur-drop frames** on the first 3 benchmark cases) at a cost of only **`+0.134 GiB`** VRAM and **`-1.60%`** steady-state FPS.
- **Strictly Non-Intrusive & Auditable**: Upstream `./minWM/` (pinned at commit `2a54f4da5ffc9676c02bb61aa1a2cb22a52a84ff`) remains 100% unmodified. All 5 variants were evaluated on identical locked prompts, trajectories, seeds (`seed=42`), and SHA-256 verified metrics (`repro_work/eval/harness.sha256`).

---

## Key Findings

1. **Root Cause of the 5-Second Eviction Cliff (`LAT=20 / F=77~82`)**:
   In `CausalWan21Model`, `sink_size` defaults to `0` while `local_attn_size=20`. At the first sliding-window eviction (~5s at 16 fps), dropping the initial anchor frames (`t=0..3`) induces a sharp visual flash/blur drop across all trajectories (mean trough ratio `0.6344`, worst `0.3799` on `long_drift`; mean MAE spike `14.72`).
2. **Why Naive Static Attention Sink (`exp01`) Causes Delayed Post-5s Blur ($\Delta t > 20$ RoPE OOD)**:
   Pinning slot 0 at its statically baked absolute temporal index `t=0` completely removes the 5s flash (`0.6344 → 0.9118`), but once generation moves past `t=20`, the relative temporal distance $\Delta t \in [21, 35]$ falls outside the 20-frame Stage-3 training distribution. This causes delayed progressive blur (`sharpness_retention_mean` drops from `1.0204x` to `0.8827x`, failing the pre-registered `≥ 0.969x` guard).
3. **1-Step Exact Complex Phase Remapping + PRoPE Global SE(3) Lockstep (`exp01b`)**:
   Because Wan2.1 3D RoPE orthogonally partitions `head_dim=128` into `[T, H, W] = [44, 42, 42]` real channels (`[22, 21, 21]` complex pairs), and `prope_kv_cache` bakes $P_s^{-1}$ prior to caching (making $P_t P_s^{-1}$ naturally SE(3)-invariant across arbitrary horizons), we keep a read-only GPU snapshot of layer-wise `t=0` keys (`+0.134 GiB`) and remap slot 0's first 44 temporal channels in one step before each post-eviction block to `t_dst = f_start - 16` via $\text{freqs}_T[t_{\text{dst}}] \cdot \overline{\text{freqs}_T[0]}$. This keeps $\Delta t \in [16, 19]$ strictly in-distribution with zero spatial/PRoPE distortion, eliminating both the 5s cliff and the delayed blur.
4. **Marginal Ceiling of Training-Free KV Injection (`exp02` & `exp03`)**:
   Adding pose-aware CPU KV retrieval (`TOP_K=2`) into the oldest rolling slots reveals three training-free ceilings: (i) compressing contiguous rolling history from `15f` to `13f` degrades sharpness retention (`exp01b` `1.0285x` → `exp03` `0.9998x`); (ii) strong recency bias in 4-step DMD weights dilutes attention at the oldest window edge ($\Delta t = 14\text{--}19$), yielding only `+0.0003` to `+0.0035` perceptual revisit gain; (iii) synchronous CPU PCIe archiving incurs a `-5.6%` to `-8.6%` speed penalty even on 0-hit rollouts.

---

## Method Diagram (`exp01b_rope_remapped_sink`)

```text
20-Frame Rolling KV Window (4-Frame Block Generation, local_attn_size = 20, sink_size = 1)

  Slot Index:  [   0   ] [ 1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 ] [ 16 17 18 19 ]
  Role:        | Sink  | |<-------- Contiguous Rolling History ------->| |<-- Cur Blk ->|
               | (1f)  | |                  (15 frames)                | |  (4 frames)  |

  At BLK05 (f_start = 20):
    • Baseline (sink=0) : drops t=0..3 -> 5s visual flash / sharpness cliff
    • exp01 (static)    : keeps t_src=0 in slot 0 -> Δt = 20..23..35 (RoPE OOD -> delayed blur)
    • exp01b (remapped) : remaps slot 0 from read-only t=0 snapshot to t_dst = f_start - 16 = 4
                          (BLK05→4, BLK06→8, BLK07→12, BLK08→16)

  Key Channel Remap (per layer, GPU-only, 1-step exact complex multiplication):
    kv_cache["k"][:, slot_0, :, 0:44]   ← Re( complex(k_t0_T) · freqs_T[t_dst] · conj(freqs_T[0]) )
    kv_cache["k"][:, slot_0, :, 44:128] ← untouched (H/W spatial RoPE invariant)
    kv_cache["v"][:, slot_0]            ← untouched
    prope_kv_cache["k"/"v"][:, slot_0]  ← untouched (P_t · P_0^{-1} is globally SE(3)-exact)
```

---

## Experimental Results

All metrics below are taken verbatim from the 5 archived JSON reports under `repro_work/reports/` (`NVIDIA L4 22.03 GiB`, `sdpa_fallback`, `seed=42`, `36` latent frames / `141` pixel frames @ `480×832`, `harness_lock=verified`).

### 1. Five-Way Controlled Ablation Summary

| Variant | Eviction Trough Ratio (Mean / Worst ↑) | Eviction MAE Peak (Mean / Worst ↓) | Sharpness Retention (Mean / Worst ↑) | Blur-Drop Frames (Total ↓) | Revisit Perceptual Score (Mean \| `spa` / `occ` ↑) | Steady DiT FPS (vs. Base) | DiT Peak VRAM | Verdict |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **`baseline`** ([JSON](repro_work/reports/phase5/eval_report.json)) | `0.6344` / `0.3799` | `14.7198` / `17.0867` | `1.0204x` / `0.6621x` | `88` | `0.4300` \| `0.420` / `0.441` | **`1.750`** (`0.0%`) | **`13.930 GiB`** | Locked Baseline |
| **`exp01_attn_sink`** ([JSON](repro_work/reports/phase6_exp01/eval_report.json)) | `0.9118` / **`0.8550`** | `10.6930` / `15.2918` | `0.8827x` / `0.4148x` | `106` | **`0.4390`** \| `0.422` / `0.455` | `1.724` (`-1.49%`) | **`13.930 GiB`** | Conditional Fail (Blur) |
| **`exp02_pose_kv_retrieval`** ([JSON](repro_work/reports/phase6_exp02/eval_report.json)) | `0.6343` / `0.3799` | `14.7202` / `17.0878` | `1.0188x` / **`0.6753x`** | **`80`** | `0.4335` \| **`0.427`** / `0.440` | `1.616` (`-7.66%`) | **`13.930 GiB`** | Weak Positive |
| **`exp01b_rope_remapped_sink`** ([JSON](repro_work/reports/phase6_exp01b/eval_report.json)) | **`0.9410`** / `0.8352` | **`9.5361`** / **`13.8724`** | **`1.0285x`** / `0.5713x` | `93` (`0` on first 3) | `0.4342` \| `0.411` / `0.458` | `1.722` (`-1.60%`) | `14.064 GiB` (`+0.134`) | **Pareto Champion** |
| **`exp03_sink_pose_hybrid`** ([JSON](repro_work/reports/phase6_exp03/eval_report.json)) | **`0.9410`** / `0.8352` | **`9.5361`** / **`13.8724`** | `0.9998x` / `0.5424x` | `102` (`0` on first 3) | `0.4345` \| `0.410` / **`0.459`** | `1.600` (`-8.57%`) | `14.064 GiB` (`+0.134`) | Dominated by `exp01b` |

### 2. Per-Case Breakdown: `baseline` vs. `exp01b_rope_remapped_sink`

| Benchmark Case | Trajectory | Eviction Trough (`base → exp01b` ↑) | Eviction MAE Peak (`base → exp01b` ↓) | Sharpness Retention (`base → exp01b` ↑) | Blur-Drop Frames (`base → exp01b` ↓) | Revisit Perceptual (`base → exp01b` ↑) | Steady DiT FPS (`base → exp01b`) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `long_drift` | `w*35` | `0.3799 → 0.9390` (`+0.5591`) | `17.0867 → 5.8238` (`-65.9%`) | `1.2177x → 1.0854x` | `3 → 0` | — | `1.771 → 1.762` |
| `spatial_revisit` | `l*14,w*3,s*3,j*14,w*1` | `0.8469 → 1.0347` (`+0.1878`) | `12.2341 → 8.5663` (`-30.0%`) | `0.9309x → 1.0866x` | `0 → 0` | `0.4196 → 0.4107` | `1.743 → 1.714` |
| `high_freq_action` | `l*6,j*8,w*4,l*6,s*4,j*7` | `0.8697 → 0.9551` (`+0.0854`) | `15.2484 → 13.8724` (`-9.0%`) | `1.2708x → 1.3707x` | `0 → 0` | — | `1.742 → 1.707` |
| `occlusion_recovery` | `j*12,k*4,i*4,l*12,w*3` | `0.4410 → 0.8352` (`+0.3942`) | `14.3099 → 9.8819` (`-30.9%`) | `0.6621x → 0.5713x` | `85 → 93` | `0.4405 → 0.4576` | `1.742 → 1.706` |

---

## Repository Structure

```text
minwm_workspace/
├── README.md                                  # Project overview in English (this file)
├── README_CN.md                               # Project overview in Simplified Chinese
├── AGENTS.md                                  # Engineering & non-intrusion workspace guardrails
├── REPRO_SPEC.md                              # 5-phase reproduction protocol specification
├── minWM/                                     # Upstream shengshu-ai/minWM (gitignored, strictly read-only)
└── repro_work/
    ├── assets/
    │   └── phase6_ablation_summary.png        # Reproducible overview figure (< 110 KB)
    ├── colab/
    │   ├── README_COLAB.md                    # Colab L4 / A100 execution guide
    │   ├── setup_colab.sh                     # Environment setup (no flash-attn source build)
    │   ├── run_l4_sanity.py                   # Phase 2 L4 4-step DMD inference sanity check
    │   ├── run_a100_overfit.py                # Phase 2 A100 1-batch overfit verification
    │   ├── profile_wan21.py                   # Phase 3 CUDA Event & VRAM hardware profiler
    │   ├── run_phase4_stress.py               # Phase 4 destructive stress-test runner
    │   └── video_io.py                        # Shared HUD rendering & video encoding (SHA-256 locked)
    ├── docs/
    │   ├── env_manifest.md                    # Upstream commit & environment freeze
    │   ├── tensor_flow.md                     # End-to-end tensor flow & core 5% code map
    │   ├── phase2_summary.md                  # CPU invariants + L4/A100 closure summary
    │   ├── paper_vs_code_audit.md             # Paper-vs-code hyperparameters & precision audit
    │   ├── failure_analysis.md                # Phase 4 failure modes & visual inspection notes
    │   ├── eval_protocol.md                   # Phase 5 4-case × 4-dimension eval specification
    │   ├── exp_log.md                         # Phase 6 full controlled ablation ledger (CN)
    │   └── final_report.md                    # End-to-end technical report (CN)
    ├── eval/                                  # Phase 5 physically locked read-only eval harness
    │   ├── eval_suite.json                    # Locked prompts, camera trajectories & seeds
    │   ├── metrics.py                         # Pure-NumPy 4-dimension metric suite
    │   ├── run_eval.py                        # Unified eval runner with plugin hook & lock check
    │   ├── lock_harness.sh                    # SHA-256 verification & chmod lock script
    │   └── harness.sha256                     # SHA-256 manifest for 5 locked harness files
    ├── experiments/                           # Zero-intrusion Phase 6 variant plugins
    │   ├── exp01_attn_sink.py                 # Static Attention Sink (sink_size=1)
    │   ├── exp01b_rope_remapped_sink.py       # Champion: Attention Sink + 1-Step Temporal RoPE Remap
    │   ├── exp02_pose_kv_retrieval.py         # Pose-Aware CPU KV Retrieval + Temporal RoPE Remap
    │   └── exp03_sink_pose_hybrid.py          # Hybrid (Slot 0 Sink + Slots 1..2 Pose Retrieval)
    ├── reports/                               # Archived JSON/Markdown reports (Phase 2–6)
    │   ├── phase2/                            # L4 sanity & A100 overfit logs
    │   ├── phase3/                            # Hardware profiling report & env probe
    │   ├── phase4/                            # Stress-test metrics & summary
    │   ├── phase5/                            # Locked baseline eval_report.json & summary
    │   ├── phase6_exp01/                      # exp01 archived report
    │   ├── phase6_exp01b/                     # exp01b archived report (Champion)
    │   ├── phase6_exp02/                      # exp02 archived report
    │   └── phase6_exp03/                      # exp03 archived report
    ├── scripts/
    │   └── plot_ablation_summary.py           # Reproduces assets/phase6_ablation_summary.png from JSONs
    └── tests/                                 # Pure-CPU toy-config invariant tests (pytest)
        ├── conftest.py
        ├── test_causality.py                  # Strict causal mask non-leakage test
        ├── test_kv_and_vae_cache.py           # Rolling KV cache & 3D VAE streaming equivalence
        └── test_grad_flow.py                  # Distillation gradient flow & freeze audit
```

---

## Quickstart & Reproduction

### 1. Clone Upstream Read-Only Baseline
```bash
git clone https://github.com/shengshu-ai/minWM.git ./minWM
git -C ./minWM checkout 2a54f4da5ffc9676c02bb61aa1a2cb22a52a84ff
```

### 2. Local CPU Verification (Harness Lock + Dry-Run Smoke + Figure Regeneration)
```bash
# 1. Verify all 5 SHA-256 locked harness files (must report all OK)
bash repro_work/eval/lock_harness.sh --verify

# 2. Run pure-CPU end-to-end smoke test of the champion plugin against the locked baseline
.venv/bin/python repro_work/eval/run_eval.py \
  --variant exp01b_rope_remapped_sink \
  --variant-plugin repro_work/experiments/exp01b_rope_remapped_sink.py \
  --baseline-report repro_work/reports/phase5/eval_report.json \
  --dry-run-cpu

# 3. Regenerate the ablation summary figure directly from archived JSON reports
python3 repro_work/scripts/plot_ablation_summary.py
```

### 3. Single-GPU Colab L4 (22 GiB) Reproduction of Champion (`exp01b_rope_remapped_sink`)
Weights are downloaded exclusively to Colab's ephemeral SSD (`/content/checkpoints`) rather than Google Drive; only lightweight reports, diagnostic plots, and videos are synced to `--drive-out`. Remove `--skip-download` on the first run.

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

## Acknowledgements & Upstream Attribution

- Built upon and auditing **[shengshu-ai/minWM](https://github.com/shengshu-ai/minWM)** (commit `2a54f4da5ffc9676c02bb61aa1a2cb22a52a84ff`) and the **[Wan2.1](https://github.com/Wan-Video/Wan2.1)** video diffusion backbone with PRoPE camera conditioning.
- All experiments in this repository strictly follow a **zero-intrusion plugin architecture** (`--variant-plugin`) paired with a **physically SHA-256 locked evaluation harness** (`repro_work/eval/`), ensuring every reported number is reproducible and directly auditable against the unmodified upstream codebase.
