# Separating Benign Micro-Slip from Grasp Failure

**Tactile-Wrist Fusion and Cost-Aware Reflex Control Under Stribeck Contact**

Manu Pareek · Atul Purohit · Arya Shah

[![Project Page](https://img.shields.io/badge/Project_Page-Live-0f766e?style=flat-square)](https://manupareekk.github.io/micro-slip-reflex/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.25707v2-b31b1b?style=flat-square)](https://arxiv.org/abs/2612.25707)
[![Paper PDF](https://img.shields.io/badge/Paper-v2_PDF-0f172a?style=flat-square)](paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)](LICENSE)

> **Note:** All experiments are in simulation (`MuJoCo`). The bundled `paper/main.pdf` and metrics below match the live **[arXiv:2612.25707v2](https://arxiv.org/abs/2612.25707)** preprint (revised 21 Dec 2026). For the original v1 exploratory study, see [`slip-timing`](https://github.com/manupareekk/slip-timing).

<p align="center">
  <img src="docs/assets/figs/fig0_overview.png" alt="Benign micro-slip trap and cross-gripper FiLM fusion pipeline" width="100%">
</p>

<p align="center">
  <a href="https://manupareekk.github.io/micro-slip-reflex/"><b>Interactive Project Page (Demo Video & Charts)</b></a> &middot;
  <a href="paper/main.pdf"><b>Paper PDF (v2)</b></a> &middot;
  <a href="https://arxiv.org/abs/2612.25707"><b>arXiv</b></a> &middot;
  <a href="results/slip_v4_results.json"><b>Raw Results JSON</b></a>
</p>

---

## TL;DR Findings

- **The benign micro-slip trap:** Safe grasps trigger local perimeter slip. Evaluating only against zero-slip holds masks false alarms: a heuristic tactile shear-lag detector drops from **0.978–1.000** zero-slip AUROC to **0.563–0.640** operational AUROC across an exploratory 2,800-episode suite and a de-collinearized 1,120-episode multi-seed benchmark (5 grippers × 7 tasks).
- **FiLM beats concatenation at low false-alarm budgets:** On the 15-feature Stribeck test split (231 slips, 189 holds), `FiLM TacWrist-Fuse` and concatenation share similar AUROC (`0.9112` vs `0.9079`), but `FiLM` catches **64.1%** vs **45.5%** of failures at 5% target disjoint FPR (exact McNemar $p=1.03\times 10^{-7}$; **46.8%** vs **17.8%** at 1% FPR).
- **RL cuts fragile-object crush nearly in half:** Across 320 feasible slips and 173 safe holds per seed, 3-seed cost-aware PPO rescues **43.1 ± 1.6%** uncrushed while cutting slip crush from **11.9%** (bounded proportional reflex) to **6.4 ± 0.4%** and excess grip impulse to **0.552 N·s**.
- **Zero-shot 3D transfer (80 episodes):** `FiLM` reaches **0.982** operational AUROC in 3D 4-DoF lift-and-pull tasks, and both proportional and zero-shot 1-DoF PPO rescue **43/43 (100%)** slips with **0%** crush (PPO carries a higher held false-boost rate: `83.8%` vs `35.1%`).

---

## Key Visuals

### Cross-Gripper Detection & Recall at Lead Time
<p align="center">
  <img src="docs/assets/figs/fig2_detector_comparison.png" alt="Cross-gripper detector comparison under Stribeck and Coulomb friction" width="96%">
</p>
<p align="center">
  <img src="docs/assets/figs/fig1_recall_at_lead_time.png" alt="Recall at minimum warning lead time" width="49%">
  <img src="docs/assets/figs/fig4_zero_shot_3d_transfer.png" alt="Zero-shot 3D 4-DoF transfer" width="49%">
</p>

### Closed-Loop Reflex Trade-Offs (3-Seed PPO, 5 Grippers)
<p align="center">
  <img src="docs/assets/figs/fig3_closed_loop_reflex.png" alt="Closed-loop reflex trade-offs across 5 grippers" width="96%">
</p>

---

## Summary of v4 Benchmark Results

### 1. Pre-Loss Detection (Stribeck Randomized Test, n=420, 231 Slips, Disjoint 5% Target FPR)

| Detector | Caught % (95% CI) | Median Warn (ms) | Held FPR % | Op. AUROC | R@25ms | R@50ms |
|---|---:|---:|---:|---:|---:|---:|
| Wrist Drop (legacy) | 0.0 (0.0–1.6) | 0.0 | 5.3 | 0.037 | 0.0% | 0.0% |
| Wrist HP Jerk | 0.9 (0.2–3.1) | 62.5 | 5.8 | 0.229 | 0.9% | 0.4% |
| Wrist 12ms EMA Vib | 0.0 (0.0–1.6) | 0.0 | 6.3 | 0.351 | 0.0% | 0.0% |
| Wrist/Grip Ratio | 9.1 (6.0–13.5) | 15.0 | 4.8 | 0.722 | 3.9% | 3.0% |
| Tactile Shear-Lag | 0.0 (0.0–1.6) | 0.0 | 5.8 | 0.563 | 0.0% | 0.0% |
| Wrist-TCN | 42.0 (35.8–48.4) | 60.0 | 6.9 | 0.837 | 34.6% | 29.0% |
| Tac-TCN | 36.8 (30.8–43.2) | 50.0 | 5.8 | 0.875 | 28.1% | 18.6% |
| TacWrist-Concat | 45.5 (39.2–51.9) | 61.0 | 11.1 | 0.908 | 38.5% | 28.1% |
| **TacWrist-FiLM (Ours)** | **64.1 (57.7–70.0)** | **58.0** | **9.5** | **0.911** | **52.4%** | **39.0%** |

### 2. Balanced 5-Gripper Closed-Loop Rescue (320 Feasible Slips, 173 Safe Held)

| Controller | Uncrushed Rescue % | Slip Crush % | Held False-Boost % | Held Crush % |
|---|---:|---:|---:|---:|
| Open-Loop | 0.0% [0.0, 1.2] | 0.0% | 0.0% | 0.0% |
| Bang-Bang (Tactile) | 0.0% [0.0, 1.2] | 0.0% | 2.3% | 2.3% |
| Bang-Bang (FiLM) | 0.0% [0.0, 1.2] | 70.0% | 6.9% | 6.9% |
| Cont. `p_slip` (Concat) | 45.3% [40.0, 50.8] | 12.2% | 46.2% | 6.4% |
| Cont. `p_slip` (FiLM) | 46.6% [41.2, 52.0] | 11.9% | 55.5% | 10.4% |
| **Cost-Aware PPO (3-Seed Mean ± SD)** | **43.1% ± 1.6%** | **6.4% ± 0.4%** | **47.0% ± 0.7%** | **6.6% ± 0.7%** |

---

## Protocol Highlights

- **15-D non-collinear features:** Drops strictly collinear wrist/grip duplicate; 9 tactile + grip channels and 6 wrist channels.
- **Strictly causal dilated TCN & FiLM:** Left-only `CausalConv1d` (dilations 1, 2, 4) with per-timestep `CausalChannelNorm` (unit-tested to `0.0` future leakage).
- **Physical domain randomization:** Per-episode variation in mass (±25%), Stribeck friction (±20%), contact stiffness (±25%), pull ramp (±20%), grasp offsets, sensor latency (0–3 ms), and drift.
- **Gripper-disjoint conformal calibration:** Fold thresholds calibrated strictly on held pulls from the 4 non-test grippers in `val`.

## Repository Structure

```text
micro-slip-reflex/
├── src/
│   └── slip_timing_v4.py       # 5-stage benchmark, LOGO-CV TCN/FiLM, 3-seed PPO, 3D transfer
├── scripts/
│   └── plot_figures.py         # Vector PDF figure generator (pdf.fonttype=42)
├── results/
│   └── slip_v4_results.json    # Complete T4 v4 run output (9,715 s)
├── figures/                    # Standalone vector PDF plots
├── paper/                      # v2_final manuscript (main.pdf, main.tex, figures/)
├── docs/                       # GitHub Pages project site (demo video, PNG figures, interactive charts)
├── CITATION.cff
├── requirements.txt
└── LICENSE
```

## Quick Start & Reproduction

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Local CPU smoke test (~2 min)
python src/slip_timing_v4.py --smoke

# Full benchmark (~2.7 h on 1x T4 GPU + 4 CPU workers)
python src/slip_timing_v4.py

# Regenerate vector PDF figures
python scripts/plot_figures.py --results results/slip_v4_results.json --outdir figures
```

## Citation

```bibtex
@article{pareek2026microslip,
  title   = {Separating Benign Micro-Slip from Grasp Failure with Tactile-Wrist Fusion},
  author  = {Pareek, Manu and Purohit, Atul and Shah, Arya},
  journal = {arXiv preprint arXiv:2612.25707},
  year    = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE).
