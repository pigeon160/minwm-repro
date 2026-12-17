"""硬不变量测试 3：Stage 3 非对称 DMD 蒸馏单步梯度流测试。

验证目标（100% 走真实 ARDMDRecipe + SelfForcingPipeline + CausalWan21Model + Wan21Model）:
1. 通过 PyTorch 原生 optimizer.register_step_pre_hook 在真实 ARDMDRecipe.train_one_step()
   的 backward() 之后、step() 之前采集各模块真实梯度范数（grad_norm）。
2. 输出 Generator、Fake Score、Real Score (Teacher)、Generator EMA、冻结 VAE 及
   PRoPE 相机条件注入层（prope_o）的完整 grad_norm 统计表。
3. 硬断言：
   - 冻结模块（real_score / generator_ema / vae）所有参数梯度严格为 None 或 0；
   - Generator step 期间 fake_score 梯度严格为 None（验证 torch.no_grad() 与 .detach() 截断）；
   - Generator 与 Fake Score 所有待训模块（含 PRoPE 相机条件注入层 prope_o）梯度严格非零且有限（无 NaN/Inf）。
"""

from __future__ import annotations

import math
from collections import OrderedDict

import torch

from conftest import (
    make_camera_inputs,
    make_toy_bidirectional_wan21,
    make_toy_causal_wan21,
)
from minwm.engine.training.recipes.ar_dmd import ARDMDRecipe
from minwm.modeling.wan21.adapter import Wan21Adapter
from minwm.modeling.wan21.vae import Wan21VAE_


def _module_group(name: str) -> str:
    if "prope_o" in name:
        return "prope_o (PRoPE 相机注入)"
    if "patch_embedding" in name:
        return "patch_embedding"
    if "text_embedding" in name:
        return "text_embedding"
    if "time_embedding" in name or "time_projection" in name:
        return "time_emb/proj"
    if ".self_attn." in name:
        return "self_attn (主干)"
    if ".cross_attn." in name:
        return "cross_attn"
    if ".ffn." in name:
        return "ffn"
    if ".norm" in name or ".modulation" in name:
        return "norm/modulation"
    if name.startswith("head."):
        return "head"
    return "other"


def _collect_grad_stats(model: torch.nn.Module) -> OrderedDict[str, dict]:
    groups: OrderedDict[str, dict] = OrderedDict()
    for name, p in model.named_parameters():
        g = _module_group(name)
        if g not in groups:
            groups[g] = {
                "num_params": 0,
                "trainable_params": 0,
                "grad_non_none": 0,
                "sq_norm": 0.0,
                "has_nonfinite": False,
            }
        st = groups[g]
        st["num_params"] += 1
        if p.requires_grad:
            st["trainable_params"] += 1
        if p.grad is not None:
            st["grad_non_none"] += 1
            if not torch.isfinite(p.grad).all():
                st["has_nonfinite"] = True
            st["sq_norm"] += float(p.grad.detach().float().pow(2).sum().item())
    for st in groups.values():
        st["grad_norm"] = math.sqrt(st["sq_norm"]) if st["grad_non_none"] > 0 else 0.0
    return groups


def _total_grad_norm(model: torch.nn.Module) -> tuple[float, int, bool]:
    sq = 0.0
    non_none = 0
    has_nonfinite = False
    for p in model.parameters():
        if p.grad is not None:
            non_none += 1
            if not torch.isfinite(p.grad).all():
                has_nonfinite = True
            sq += float(p.grad.detach().float().pow(2).sum().item())
    return math.sqrt(sq), non_none, has_nonfinite


def _format_stats_table(title: str, rows: list[tuple[str, str, str, int, int, float, bool]]) -> str:
    lines = [
        f"\n================ {title} ================",
        f"{'模型角色':<18} | {'子模块分组':<24} | {'状态':<8} | {'参数张量':>8} | {'有梯度数':>8} | {'grad_norm':>12} | {'有限':>4}",
        "-" * 102,
    ]
    for role, grp, status, n_p, n_g, gnorm, finite in rows:
        lines.append(
            f"{role:<18} | {grp:<24} | {status:<8} | {n_p:>8d} | {n_g:>8d} | {gnorm:>12.6e} | {str(finite):>4}"
        )
    lines.append("=" * 102)
    return "\n".join(lines)


def test_dmd_distillation_grad_flow_single_step():
    """单步真实 ARDMDRecipe 蒸馏（Generator + Critic）梯度流与截断断言。"""
    torch.manual_seed(2026)
    B, F, C, H, W = 1, 4, 4, 8, 8
    text_len, text_dim = 8, 32

    # 1. 实例化真实 4 份 DiT 模型 + 1 份冻结 3D Causal VAE
    generator = make_toy_causal_wan21(
        in_dim=C, out_dim=C, num_frame_per_block=2, local_attn_size=-1, use_prope=True, seed=11
    ).train()
    generator_ema = make_toy_causal_wan21(
        in_dim=C, out_dim=C, num_frame_per_block=2, local_attn_size=-1, use_prope=True, seed=11
    ).eval()
    generator_ema.requires_grad_(False)

    real_score = make_toy_bidirectional_wan21(
        in_dim=C, out_dim=C, use_prope=True, seed=22
    ).eval()
    real_score.requires_grad_(False)

    fake_score = make_toy_bidirectional_wan21(
        in_dim=C, out_dim=C, use_prope=True, seed=33
    ).train()

    vae_frozen = Wan21VAE_(
        dim=16, z_dim=C, dim_mult=[1, 2, 2, 2], num_res_blocks=1,
        attn_scales=[], temperal_downsample=[False, True, True], dropout=0.0,
    ).eval()
    vae_frozen.requires_grad_(False)

    # 2. 构造真实 ARDMDRecipe（开启 self_rollout_use_prope_cache=True）
    gen_adapter = Wan21Adapter(causal=True, text_len=text_len, text_dim=text_dim, dtype="float32")
    score_adapter = Wan21Adapter(causal=False, text_len=text_len, text_dim=text_dim, dtype="float32")

    recipe = ARDMDRecipe(
        optimizer=dict(lr=1e-4, betas=(0.0, 0.999), weight_decay=0.0),
        critic_optimizer=dict(lr=1e-4, betas=(0.0, 0.999), weight_decay=0.0),
        adapter=gen_adapter,
        score_adapter=score_adapter,
        max_grad_norm=10.0,
        num_train_timesteps=1000,
        timestep_shift=5.0,
        denoising_step_list=[1000, 500],
        warp_denoising_step=True,
        num_frame_per_block=2,
        dfake_gen_update_ratio=1,
        guidance_scale=3.0,
        use_rollout_min_timestep=False,
        use_rollout_max_timestep=False,
        score_timestep_shift=True,
        score_timestep_clip=(20.0, 980.0),
        score_timestep_discrete=True,
        cfg_base="cond",
        generator_ema_decay=0.99,
        generator_ema_start_step=0,
        critic_schedule="every_step",
        normalize_mode="per_sample",
        sigma_min=0.0,
        extra_one_step=True,
        self_rollout_use_prope_cache=True,
    )

    aux_models = {
        "real_score": real_score,
        "fake_score": fake_score,
        "generator_ema": generator_ema,
    }
    optimizers = {
        **recipe.build_optimizers(generator),
        **recipe.build_auxiliary_optimizers(aux_models),
    }

    # 3. 通过 PyTorch 原生 step_pre_hook 在 backward 后、step 前捕获真实梯度
    captured: dict[str, dict] = {}

    def _on_gen_pre_step(_opt, _args, _kwargs):
        captured["gen_step"] = {
            "generator_groups": _collect_grad_stats(generator),
            "generator_total": _total_grad_norm(generator),
            "fake_score_during_gen": _total_grad_norm(fake_score),
            "real_score_during_gen": _total_grad_norm(real_score),
            "generator_ema_during_gen": _total_grad_norm(generator_ema),
            "vae_during_gen": _total_grad_norm(vae_frozen),
        }

    def _on_critic_pre_step(_opt, _args, _kwargs):
        captured["critic_step"] = {
            "fake_score_groups": _collect_grad_stats(fake_score),
            "fake_score_total": _total_grad_norm(fake_score),
            "real_score_during_critic": _total_grad_norm(real_score),
            "generator_ema_during_critic": _total_grad_norm(generator_ema),
            "vae_during_critic": _total_grad_norm(vae_frozen),
        }

    optimizers["generator"].register_step_pre_hook(_on_gen_pre_step)
    optimizers["critic"].register_step_pre_hook(_on_critic_pre_step)

    # 4. 构造合法训练 batch 并执行单步蒸馏
    viewmats, Ks = make_camera_inputs(B, F, seed=42, dtype=torch.float32)
    # 先用冻结 VAE 编码一段极小合成视频作为 clean_latent，验证 VAE 在输入链路上严格无梯度
    with torch.no_grad():
        scale = [torch.zeros(C, dtype=torch.float32), torch.ones(C, dtype=torch.float32)]
        dummy_video = torch.randn(B, 3, 1 + (F - 1) * 4, H * 8, W * 8, dtype=torch.float32)
        clean_latent = vae_frozen.encode(dummy_video, scale).permute(0, 2, 1, 3, 4).contiguous()

    batch = {
        "clean_latent": clean_latent,
        "prompts": ["a toy camera walk scene"],
        "viewmats": viewmats,
        "Ks": Ks,
    }

    metrics = recipe.train_one_step(
        generator,
        batch,
        optimizers,
        step=0,
        auxiliary_models=aux_models,
    )

    assert "gen_step" in captured and "critic_step" in captured
    assert math.isfinite(metrics["generator_loss"]) and math.isfinite(metrics["critic_loss"])

    # 5. 汇总并打印 grad_norm 统计表
    rows = []
    for grp, st in captured["gen_step"]["generator_groups"].items():
        rows.append((
            "Generator",
            grp,
            "TRAIN",
            st["num_params"],
            st["grad_non_none"],
            st["grad_norm"],
            not st["has_nonfinite"],
        ))
    for grp, st in captured["critic_step"]["fake_score_groups"].items():
        rows.append((
            "Fake Score",
            grp,
            "TRAIN",
            st["num_params"],
            st["grad_non_none"],
            st["grad_norm"],
            not st["has_nonfinite"],
        ))

    for role, key in [
        ("Real Score(Tea)", "real_score_during_gen"),
        ("Generator EMA", "generator_ema_during_gen"),
        ("3D Causal VAE", "vae_during_gen"),
    ]:
        gn, nn_cnt, nf = captured["gen_step"][key]
        total_p = len(list(
            (real_score if "Real" in role else generator_ema if "EMA" in role else vae_frozen).parameters()
        ))
        rows.append((role, "ALL (frozen)", "FROZEN", total_p, nn_cnt, gn, not nf))

    print(_format_stats_table("Stage 3 DMD 单步蒸馏 grad_norm 统计表", rows))
    print(f"Step 0 metrics: generator_loss={metrics['generator_loss']:.6f}, critic_loss={metrics['critic_loss']:.6f}")

    # 6. 硬不变量断言
    # (a) 冻结模块梯度严格为 None 或 0
    for phase_key, role_key in [
        ("gen_step", "real_score_during_gen"),
        ("gen_step", "generator_ema_during_gen"),
        ("gen_step", "vae_during_gen"),
        ("gen_step", "fake_score_during_gen"),  # Generator step 期间 fake_score 必须无梯度
        ("critic_step", "real_score_during_critic"),
        ("critic_step", "generator_ema_during_critic"),
        ("critic_step", "vae_during_critic"),
    ]:
        gn, nn_cnt, nf = captured[phase_key][role_key]
        assert not nf, f"{phase_key}/{role_key} 出现非有限梯度！"
        assert nn_cnt == 0 and gn == 0.0, (
            f"冻结或截断模块 {phase_key}/{role_key} 发生梯度泄露: non_none={nn_cnt}, grad_norm={gn}"
        )

    # (b) Generator 待训模块（含 PRoPE 相机条件注入层）均有非零有限梯度
    gen_groups = captured["gen_step"]["generator_groups"]
    for grp, st in gen_groups.items():
        assert not st["has_nonfinite"], f"Generator/{grp} 梯度包含 NaN/Inf！"
        assert st["grad_non_none"] == st["trainable_params"], (
            f"Generator/{grp} 存在无梯度死参数: {st['grad_non_none']}/{st['trainable_params']}"
        )
        assert st["grad_norm"] > 0.0, f"Generator/{grp} 梯度范数为 0（疑似误写 .detach()）！"
    assert "prope_o (PRoPE 相机注入)" in gen_groups and gen_groups["prope_o (PRoPE 相机注入)"]["grad_norm"] > 0.0

    # (c) Fake Score 待训模块（含 PRoPE 相机条件注入层）均有非零有限梯度
    fake_groups = captured["critic_step"]["fake_score_groups"]
    for grp, st in fake_groups.items():
        assert not st["has_nonfinite"], f"Fake Score/{grp} 梯度包含 NaN/Inf！"
        assert st["grad_non_none"] == st["trainable_params"], (
            f"Fake Score/{grp} 存在无梯度死参数: {st['grad_non_none']}/{st['trainable_params']}"
        )
        assert st["grad_norm"] > 0.0, f"Fake Score/{grp} 梯度范数为 0！"
    assert "prope_o (PRoPE 相机注入)" in fake_groups and fake_groups["prope_o (PRoPE 相机注入)"]["grad_norm"] > 0.0
