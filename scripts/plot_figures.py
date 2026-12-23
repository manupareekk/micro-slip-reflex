"""Generate publication-quality vector PDF figures (pdf.fonttype=42, zero raster images)
from `results/slip_v4_results.json`.

Usage:
    python scripts/plot_figures.py --results results/slip_v4_results.json --outdir figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _configure_matplotlib() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })


DET_LABELS = {
    "wrist_drop_legacy": "Wrist Drop",
    "wrist_hp_jerk": "Wrist HP Jerk",
    "wrist_ema_vib": "Wrist 12ms EMA Vib",
    "wrist_grip_ratio": "Wrist/Grip Ratio",
    "tactile_shear_lag": "Tactile Shear-Lag",
    "wrist_tcn": "Wrist-TCN",
    "tac_tcn": "Tac-TCN",
    "tacwrist_concat_tcn": "TacWrist-Concat",
    "tacwrist_film_fuse": "TacWrist-FiLM (Ours)",
}

DET_COLORS = {
    "wrist_drop_legacy": "#999999",
    "wrist_hp_jerk": "#7f7f7f",
    "wrist_ema_vib": "#8c564b",
    "wrist_grip_ratio": "#bcbd22",
    "tactile_shear_lag": "#ff7f0e",
    "wrist_tcn": "#9467bd",
    "tac_tcn": "#2ca02c",
    "tacwrist_concat_tcn": "#1f77b4",
    "tacwrist_film_fuse": "#d62728",
}


def plot_recall_at_lead_time(data: dict[str, Any], outdir: Path) -> None:
    """Figure 1: Recall-at-lead-time across ALL failures (>= {10,25,50,75,100} ms) at 5% FPR."""
    rows_5 = {r["detector"]: r for r in data["calibrated_roc_table"] if abs(r["target_fpr"] - 0.05) < 1e-6}
    leads = [10, 25, 50, 75, 100]
    order = ["tactile_shear_lag", "wrist_tcn", "tac_tcn", "tacwrist_concat_tcn", "tacwrist_film_fuse"]

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for det in order:
        if det not in rows_5:
            continue
        rmap = rows_5[det]["recall_at_lead_ms"]
        ys = [rmap[f"ge_{L}ms"]["pct"] for L in leads]
        lo = [rmap[f"ge_{L}ms"]["pct"] - rmap[f"ge_{L}ms"]["ci95"][0] for L in leads]
        hi = [rmap[f"ge_{L}ms"]["ci95"][1] - rmap[f"ge_{L}ms"]["pct"] for L in leads]
        lw = 2.4 if det == "tacwrist_film_fuse" else 1.7
        marker = "o" if det == "tacwrist_film_fuse" else "s"
        ax.errorbar(
            leads, ys, yerr=[lo, hi], label=DET_LABELS[det], color=DET_COLORS[det],
            linewidth=lw, marker=marker, markersize=5.0, capsize=3.0,
        )

    ax.set_xlabel("Minimum Lead Time Before Grasp Loss (ms)")
    ax.set_ylabel("Recall Across All Test Failures (%)")
    ax.set_title("Recall-at-Lead-Time under Gripper-Disjoint 5% Conformal FPR")
    ax.set_xticks(leads)
    ax.set_ylim(0, 105)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")
    fig.tight_layout()
    fig.savefig(outdir / "fig1_recall_at_lead_time.pdf", format="pdf")
    plt.close(fig)


def plot_detector_comparison(data: dict[str, Any], outdir: Path) -> None:
    """Figure 2: Pre-loss AUROC & 5%-FPR Caught% across all 9 detectors + Coulomb vs Stribeck."""
    rows_5 = {r["detector"]: r for r in data["calibrated_roc_table"] if abs(r["target_fpr"] - 0.05) < 1e-6}
    order = list(DET_LABELS.keys())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Left: Caught% with Wilson 95% CI + AUROC annotations
    y_pos = np.arange(len(order))
    caught = [rows_5[d]["caught_pct"] for d in order]
    err_lo = [rows_5[d]["caught_pct"] - rows_5[d]["caught_ci95"][0] for d in order]
    err_hi = [rows_5[d]["caught_ci95"][1] - rows_5[d]["caught_pct"] for d in order]
    colors = [DET_COLORS[d] for d in order]
    ax1.barh(y_pos, caught, xerr=[err_lo, err_hi], color=colors, alpha=0.88, capsize=2.5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([DET_LABELS[d] for d in order])
    ax1.set_xlabel("Pre-Loss Failures Caught at 5% Disjoint FPR (%)")
    ax1.set_title("Stribeck Randomized Test (n=420)")
    ax1.set_xlim(0, 112)
    for i, d in enumerate(order):
        au = rows_5[d]["auroc_preloss"]
        ax1.text(min(109, caught[i] + err_hi[i] + 1.5), i, f"AUC {au:.3f}", va="center", fontsize=7.5)

    # Right: Coulomb vs Stribeck AUROC comparison
    phys = data["coulomb_vs_stribeck"]
    p_dets = ["wrist_ema_vib", "wrist_grip_ratio", "tactile_shear_lag", "wrist_tcn", "tac_tcn", "tacwrist_concat_tcn", "tacwrist_film_fuse"]
    c_auc = [next(r["auroc_preloss"] for r in phys if r["regime"] == "coulomb" and r["detector"] == d) for d in p_dets]
    s_auc = [next(r["auroc_preloss"] for r in phys if r["regime"] == "stribeck" and r["detector"] == d) for d in p_dets]
    x = np.arange(len(p_dets))
    w = 0.36
    ax2.bar(x - w / 2, c_auc, w, label="Coulomb (mu_k = mu_s)", color="#5b84b1", alpha=0.85)
    ax2.bar(x + w / 2, s_auc, w, label="Stribeck (mu_k ~ 0.7 mu_s)", color="#d62728", alpha=0.88)
    ax2.set_xticks(x)
    ax2.set_xticklabels([DET_LABELS[d].replace(" (Ours)", "") for d in p_dets], rotation=32, ha="right")
    ax2.set_ylabel("Pre-Loss AUROC")
    ax2.set_title("Coulomb vs. Stribeck Contact Regimes")
    ax2.set_ylim(0.4, 1.05)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower right")

    fig.tight_layout()
    fig.savefig(outdir / "fig2_detector_comparison.pdf", format="pdf")
    plt.close(fig)


def plot_closed_loop_reflex(data: dict[str, Any], outdir: Path) -> None:
    """Figure 3: Balanced 5-Gripper Closed-Loop Rescue Pareto + Per-Gripper Breakdown."""
    reflex = data["cost_aware_reflex"]
    label_map = {
        "open_loop_nominal": "Open-Loop",
        "bang_bang_tactile": "Bang-Bang\n(Tactile)",
        "bang_bang_film": "Bang-Bang\n(FiLM)",
        "p_slip_concat": "Cont. p_slip\n(Concat)",
        "p_slip_film": "Cont. p_slip\n(FiLM)",
        "ppo_cost_aware_3seed_mean": "Cost-Aware PPO\n(3-Seed Mean)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))

    names, resc, resc_lo, resc_hi, crush_s, crush_h = [], [], [], [], [], []
    for r in reflex:
        m = r["method"]
        if m not in label_map:
            continue
        names.append(label_map[m])
        if m == "ppo_cost_aware_3seed_mean":
            p = r["pooled_across_seeds"]
            resc.append(r["uncrushed_rescue_pct_mean"])
            resc_lo.append(r["uncrushed_rescue_pct_std"])
            resc_hi.append(r["uncrushed_rescue_pct_std"])
            crush_s.append(r["slip_crush_pct_mean"])
            crush_h.append(r["held_crush_pct_mean"])
        else:
            resc.append(r["uncrushed_rescue_pct"])
            resc_lo.append(r["uncrushed_rescue_pct"] - r["uncrushed_rescue_ci95"][0])
            resc_hi.append(r["uncrushed_rescue_ci95"][1] - r["uncrushed_rescue_pct"])
            crush_s.append(r["slip_crush_pct"])
            crush_h.append(r["held_crush_pct"])

    x = np.arange(len(names))
    w = 0.27
    ax1.bar(x - w, resc, w, yerr=[resc_lo, resc_hi], label="Uncrushed Rescue %", color="#2ca02c", capsize=2.5)
    ax1.bar(x, crush_s, w, label="Slip Crush %", color="#d62728", alpha=0.85)
    ax1.bar(x + w, crush_h, w, label="Held Crush %", color="#ff7f0e", alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.0)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Balanced 5-Gripper Closed-Loop Reflex")
    ax1.set_ylim(0, 108)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left")

    # Right: Per-gripper Uncrushed Rescue for p_slip_concat, p_slip_film, and PPO (pooled)
    g_order = ["franka_hand", "robotiq_2f85", "so_arm_jaw", "finray_tpu", "digit_gel"]
    g_labels = ["Franka", "Robotiq\n2F-85", "SO-ARM\nJaw", "FinRay\nTPU", "DIGIT\nGel"]
    row_map = {r["method"]: r for r in reflex}
    gx = np.arange(len(g_order))
    gw = 0.26
    for idx, (mkey, lbl, col) in enumerate([
        ("p_slip_concat", "Cont. p_slip (Concat)", "#1f77b4"),
        ("p_slip_film", "Cont. p_slip (FiLM)", "#9467bd"),
        ("ppo_cost_aware_3seed_mean", "Cost-Aware PPO (3-Seed)", "#2ca02c"),
    ]):
        if mkey not in row_map:
            continue
        pg = row_map[mkey]["pooled_across_seeds"]["per_gripper"] if mkey == "ppo_cost_aware_3seed_mean" else row_map[mkey]["per_gripper"]
        vals = [pg[g]["uncrushed_rescue_pct"] if g in pg else 0.0 for g in g_order]
        ax2.bar(gx + (idx - 1) * gw, vals, gw, label=lbl, color=col, alpha=0.88)

    ax2.set_xticks(gx)
    ax2.set_xticklabels(g_labels)
    ax2.set_ylabel("Uncrushed Rescue (%)")
    ax2.set_title("Per-Gripper Zero-Shot LOGO-CV Rescue")
    ax2.set_ylim(0, 108)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")

    fig.tight_layout()
    fig.savefig(outdir / "fig3_closed_loop_reflex.pdf", format="pdf")
    plt.close(fig)


def plot_3d_transfer(data: dict[str, Any], outdir: Path) -> None:
    """Figure 4: Zero-Shot 1-DoF -> 3D 4-DoF Policy Transfer (Overall + Per-Task)."""
    v3d = data["validation_3d"]
    ctrl_order = ["open_loop", "bang_bang", "bounded_reflex", "ppo_zero_shot_3d"]
    ctrl_labels = ["Open-Loop", "Bang-Bang", "Bounded\nProp. Reflex", "1-DoF PPO\n(Zero-Shot 3D)"]
    tasks = [("overall", "Overall (3D 4-DoF)"), ("compliant_lift_3d", "Compliant Lift 3D"), ("friction_pull_3d", "Friction Pull 3D")]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), sharey=True)
    for ax, (tkey, title) in zip(axes, tasks):
        sub = v3d["overall"] if tkey == "overall" else v3d["per_task"][tkey]
        rmap = sub["reflex_3d"]
        x = np.arange(len(ctrl_order))
        w = 0.27
        resc = [rmap[c]["uncrushed_rescue_pct"] for c in ctrl_order]
        r_lo = [rmap[c]["uncrushed_rescue_pct"] - rmap[c]["uncrushed_rescue_ci95"][0] for c in ctrl_order]
        r_hi = [rmap[c]["uncrushed_rescue_ci95"][1] - rmap[c]["uncrushed_rescue_pct"] for c in ctrl_order]
        sc = [rmap[c]["slip_crush_pct"] for c in ctrl_order]
        hc = [rmap[c]["held_crush_pct"] for c in ctrl_order]

        ax.bar(x - w, resc, w, yerr=[r_lo, r_hi], label="Uncrushed Rescue %", color="#2ca02c", capsize=2.5)
        ax.bar(x, sc, w, label="Slip Crush %", color="#d62728", alpha=0.85)
        ax.bar(x + w, hc, w, label="Held Crush %", color="#ff7f0e", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(ctrl_labels, fontsize=7.8)
        ax.set_title(f"{title}\n(slips={sub['n_slips']}, held={sub['n_held']})")
        ax.set_ylim(0, 112)
        if tkey == "overall":
            ax.set_ylabel("Percentage (%)")
            ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(outdir / "fig4_zero_shot_3d_transfer.pdf", format="pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results/slip_v4_results.json"))
    parser.add_argument("--outdir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    _configure_matplotlib()
    args.outdir.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.results.read_text())
    plot_recall_at_lead_time(data, args.outdir)
    plot_detector_comparison(data, args.outdir)
    plot_closed_loop_reflex(data, args.outdir)
    plot_3d_transfer(data, args.outdir)
    print(f"Generated 4 vector PDF figures in {args.outdir}")


if __name__ == "__main__":
    main()
