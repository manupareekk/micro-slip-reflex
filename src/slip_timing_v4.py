"""Micro-Slip v4: Physically Randomized Stribeck/Coulomb Benchmark, Causal Dilated FiLM
TacWrist-Fuse (15-D non-collinear features, strictly gripper-disjoint conformal calibration),
Paired Warning-Time & Recall-at-Lead-Time Analysis, Balanced 5-Gripper Multi-Seed Cost-Aware
PPO Reflex (strict Val checkpoint selection), Hardware Sensitivity, and Zero-Shot 1-DoF -> 3D
4-DoF PPO Policy Transfer.

Paper: "Separating Benign Micro-Slip from Grasp Failure: Cross-Gripper FiLM Tactile-Wrist
Fusion and Cost-Aware Reflex Control under Stribeck Contact" (arXiv:2612.25707).
"""

from __future__ import annotations

import itertools
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "mujoco", "scipy", "scikit-learn"],
        check=True,
    )

import mujoco
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------------
# Gripper & Task Specifications
# ---------------------------------------------------------------------------

GRIPPERS: dict[str, dict[str, Any]] = {
    "franka_hand": dict(nx=9, ny=6, pitch=0.002, dome_r=0.05, kn=2000, kt=600, mu=0.6, fmax=70, tau=0.08),
    "robotiq_2f85": dict(nx=11, ny=8, pitch=0.002, dome_r=0.08, kn=1500, kt=400, mu=1.0, fmax=235, tau=0.03),
    "so_arm_jaw": dict(nx=8, ny=5, pitch=0.002, dome_r=0.20, kn=8000, kt=4000, mu=0.35, fmax=25, tau=0.05),
    "finray_tpu": dict(nx=14, ny=6, pitch=0.003, dome_r=0.03, kn=400, kt=120, mu=1.0, fmax=30, tau=0.06),
    "digit_gel": dict(nx=9, ny=8, pitch=0.002, dome_r=0.015, kn=300, kt=150, mu=1.1, fmax=40, tau=0.03),
}

TASKS: dict[str, dict[str, Any]] = {
    "drawer_light": dict(mass=1.5, damp=3, fric=2, catch=0, catch_d=0.01, prof="lin", gravity=False, handle_hx=0.006, mu_scale=1.0),
    "drawer_softclose": dict(mass=8.0, damp=40, fric=6, catch=30, catch_d=0.010, prof="lin", gravity=False, handle_hx=0.006, mu_scale=1.0),
    "cabinet_magnet": dict(mass=2.5, damp=2, fric=1, catch=25, catch_d=0.003, prof="exp", gravity=False, handle_hx=0.006, mu_scale=1.0),
    "jug_lift": dict(mass=3.0, damp=0, fric=0, catch=0, catch_d=0.01, prof="lin", gravity=True, handle_hx=0.010, mu_scale=1.0),
    "tight_book": dict(mass=0.8, damp=5, fric=18, catch=10, catch_d=0.002, prof="lin", gravity=False, handle_hx=0.012, mu_scale=1.0),
    "unplug": dict(mass=0.2, damp=0, fric=3, catch=35, catch_d=0.004, prof="lin", gravity=False, handle_hx=0.008, mu_scale=1.0),
    "wet_handle": dict(mass=4.0, damp=20, fric=4, catch=15, catch_d=0.010, prof="lin", gravity=False, handle_hx=0.006, mu_scale=0.4),
}

HANDLE_HZ = 0.006
TAX_M = 5e-3
SAMPLE_HZ = 1000
SEQ_WIN = 24

# Clean 15-D non-collinear dimensionless feature specification
# (collinear v3 feat[11] = fw_lpf / max(2*grip, 1) == 0.5 * feat[8] removed)
FEATURE_NAMES: list[str] = [
    "tac_lag_max",             # 0
    "tac_lag_mean",            # 1
    "tac_p90_norm",            # 2
    "tac_p10_norm",            # 3
    "tac_spread",              # 4
    "tac_cv_max",              # 5
    "tac_load_norm",           # 6
    "tac_asym",                # 7
    "wrist_force_grip_ratio",  # 8
    "wrist_df_dt_norm",        # 9
    "wrist_bpf_norm",          # 10
    "grip_cmd_norm",           # 11
    "wrist_hp_resid_norm",     # 12
    "wrist_ema_vib_ratio",     # 13  (12 ms EMA of 35-220 Hz bandpass wrist force)
    "wrist_df_neg_norm",       # 14
]
FEAT_DIM = len(FEATURE_NAMES)
TAC_CH = [0, 1, 2, 3, 4, 5, 6, 7, 11]
WRI_CH = [8, 9, 10, 12, 13, 14]
FUSE_CH = list(range(FEAT_DIM))

SF_GRID = (0.65, 0.90, 1.25, 1.85)
LEAD_MS_GRID = (10, 25, 50, 75, 100)


# ---------------------------------------------------------------------------
# Statistics Helpers
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion (in percent)."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)


def bootstrap_median_ci(vals: np.ndarray, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap CI for the median."""
    if len(vals) == 0:
        return 0.0, 0.0
    if len(vals) == 1:
        v = float(vals[0])
        return round(v, 2), round(v, 2)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    meds = np.median(vals[idx], axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return round(float(lo), 2), round(float(hi), 2)


# ---------------------------------------------------------------------------
# MuJoCo 1-DoF Environment & True Physical Domain Randomization
# ---------------------------------------------------------------------------

def taxel_xy(g: dict[str, Any]) -> list[tuple[float, float]]:
    xs = (np.arange(g["nx"]) - (g["nx"] - 1) / 2) * g["pitch"]
    ys = (np.arange(g["ny"]) - (g["ny"] - 1) / 2) * g["pitch"]
    return [(float(x), float(y)) for x in xs for y in ys]


def needed_grip(g: str, t: str, v: float = 0.18, mass_scale: float = 1.0, mu_rand: float = 1.0, ta_scale: float = 1.0) -> float:
    G, P = GRIPPERS[g], TASKS[t]
    mass = P["mass"] * mass_scale
    ta = 0.08 * ta_scale
    pull = P["catch"] + P["fric"] + P["damp"] * v + mass * v / ta + (mass * 9.81 if P["gravity"] else 0.0)
    return pull / (2.0 * G["mu"] * P["mu_scale"] * mu_rand)


def sample_episode_params(
    gripper: str, task: str, sf: float, stribeck_base: float, seed: int,
    *, dome_scale: float = 1.0, k_scale_override: float | None = None,
) -> dict[str, Any]:
    """Sample true physical domain randomization parameters deterministically from `seed`."""
    rng = np.random.default_rng(seed)
    mass_scale = float(rng.uniform(0.75, 1.25))
    mu_rand = float(rng.uniform(0.80, 1.20))
    if stribeck_base < 0.999:
        stribeck_ratio = float(np.clip(stribeck_base * rng.uniform(0.80, 1.20), 0.45, 0.92))
    else:
        stribeck_ratio = 1.0
    k_scale = float(k_scale_override) if k_scale_override is not None else float(rng.uniform(0.75, 1.25))
    v = float(0.18 * rng.uniform(0.80, 1.20))
    ta = float(0.08 * rng.uniform(0.80, 1.20))
    z_offset = float(rng.uniform(-0.0010, 0.0010))
    x_offset = float(rng.uniform(-0.0020, 0.0020))
    sensor_delay_ms = int(rng.integers(0, 4))  # 0, 1, 2, or 3 ms
    wrist_drift = float(rng.uniform(-0.30, 0.30))
    wrist_bias = float(rng.uniform(-0.15, 0.15))
    tac_drift = float(rng.uniform(-0.015, 0.015))

    # Nominal grip command uses nominal task parameters (robot does not know true randomized params)
    need_nom = needed_grip(gripper, task, 0.18)
    grip = float(min(sf * need_nom, GRIPPERS[gripper]["fmax"]))
    need_true = needed_grip(gripper, task, v, mass_scale=mass_scale, mu_rand=mu_rand, ta_scale=ta / 0.08)

    return {
        "gripper": gripper,
        "task": task,
        "sf": float(sf),
        "grip": grip,
        "v": v,
        "ta": ta,
        "mass_scale": mass_scale,
        "mu_rand": mu_rand,
        "stribeck_base": float(stribeck_base),
        "stribeck_ratio": stribeck_ratio,
        "k_scale": k_scale,
        "dome_scale": float(dome_scale),
        "z_offset": z_offset,
        "x_offset": x_offset,
        "sensor_delay_ms": sensor_delay_ms,
        "wrist_drift": wrist_drift,
        "wrist_bias": wrist_bias,
        "tac_drift": tac_drift,
        "need_true": float(need_true),
        "seed": int(seed),
    }


def build_xml(
    g: dict[str, Any], task: dict[str, Any], mu_s: float, *,
    kp: float = 3000.0, dome_scale: float = 1.0, k_scale: float = 1.0,
    mass_scale: float = 1.0, z_offset: float = 0.0, x_offset: float = 0.0,
) -> str:
    tax = []
    kn, kt = g["kn"] * k_scale, g["kt"] * k_scale
    dome_r = g["dome_r"] * dome_scale
    for side, sgn in (("u", 1), ("l", -1)):
        bodies = []
        for i, (x, y) in enumerate(taxel_xy(g)):
            sag = (x * x + y * y) / (2.0 * dome_r)
            z = -sgn * (0.0012 - sag)
            bodies.append(f"""
          <body name="t{side}{i}" pos="{x:.5f} {y:.5f} {z:.5f}">
            <joint name="tn{side}{i}" type="slide" axis="0 0 1" stiffness="{kn}" damping="{2*np.sqrt(kn*TAX_M):.4f}" range="-0.006 0.006" limited="true"/>
            <joint name="tt{side}{i}" type="slide" axis="1 0 0" stiffness="{kt}" damping="{2*np.sqrt(kt*TAX_M):.4f}"/>
            <geom name="g{side}{i}" type="sphere" size="0.0008" mass="{TAX_M}" contype="1" conaffinity="0" priority="1"
                  friction="{mu_s} 0.005 0.0001" condim="3" solref="0.0005 1" solimp="0.95 0.99 0.0002"/>
          </body>""")
        tax.append("".join(bodies))
    padx = (g["nx"] - 1) / 2 * g["pitch"] + 0.001
    pady = (g["ny"] - 1) / 2 * g["pitch"] + 0.001
    mass = task["mass"] * mass_scale
    hand_x = 0.03 + x_offset
    return f"""
<mujoco model="pull_slip_v4">
  <option timestep="0.0002" gravity="0 0 0" cone="elliptic" impratio="20" noslip_iterations="15" integrator="implicitfast"/>
  <worldbody>
    <body name="drawer" pos="0 0 0">
      <joint name="dx" type="slide" axis="1 0 0" damping="{task['damp']}" frictionloss="{task['fric']}" range="0 0.4" limited="true"/>
      <geom type="box" size="0.05 0.05 0.05" pos="-0.08 0 0" mass="{mass}" contype="0" conaffinity="0" rgba=".7 .55 .35 1"/>
      <geom name="handle" type="box" size="{task['handle_hx']} 0.05 {HANDLE_HZ}" pos="0.03 0 0" mass="0.001" contype="0" conaffinity="1" priority="0"
            friction="{mu_s} 0.005 0.0001" rgba=".8 .8 .8 1"/>
    </body>
    <body name="hand" pos="{hand_x:.5f} 0 {z_offset:.5f}">
      <joint name="hx" type="slide" axis="1 0 0" damping="1"/>
      <site name="wrist" pos="0 0 0"/>
      <geom type="box" size="0.012 0.03 0.03" pos="0.06 0 0" mass="0.6" contype="0" conaffinity="0"/>
      <body name="fu" pos="0 0 {HANDLE_HZ + 0.0015}">
        <joint name="fzu" type="slide" axis="0 0 1" range="-0.009 0.01" limited="true" damping="20"/>
        <geom type="box" size="{padx} {pady} 0.003" pos="0 0 0.003" mass="0.05" contype="0" conaffinity="0"/>
        {tax[0]}
      </body>
      <body name="fl" pos="0 0 {-(HANDLE_HZ + 0.0015)}">
        <joint name="fzl" type="slide" axis="0 0 1" range="-0.01 0.009" limited="true" damping="20"/>
        <geom type="box" size="{padx} {pady} 0.003" pos="0 0 -0.003" mass="0.05" contype="0" conaffinity="0"/>
        {tax[1]}
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="pull" joint="hx" kp="{kp}" kv="{2*np.sqrt(kp*0.8):.2f}"/>
    <motor name="gu" joint="fzu" gear="-1"/>
    <motor name="gl" joint="fzl" gear="1"/>
  </actuator>
  <sensor>
    <force name="ft_f" site="wrist"/>
  </sensor>
</mujoco>"""


def extract_step_features(
    fn: np.ndarray,
    shear_mag: np.ndarray,
    npad: int,
    fw_raw: float,
    fw_lpf: float,
    fw_prev: float,
    fw_bpf: float,
    fmax_lpf: float,
    vib_ema: float,
    grip_cmd: float,
    rng: np.random.Generator,
    tac_drift_val: float = 0.0,
) -> tuple[np.ndarray, float, float, float, float]:
    """Compute clean 15-D non-collinear multimodal feature vector at 1 kHz + analytical scores.

    `shear_mag` is per-taxel tangential shear force magnitude (|kt * delta| in 1-DoF,
    or hypot(ft_x, ft_z) in 3D), enabling direct zero-shot 1-DoF -> 3D feature transfer.
    """
    d = np.abs(shear_mag + 0.0005 * rng.standard_normal(shear_mag.shape))
    f = fn + tac_drift_val + 0.005 * rng.standard_normal(fn.shape)

    pad_lags, pad_p90, pad_p10, pad_fn_sum, pad_shear_cv = [], [], [], [], []
    for sl in (slice(0, npad), slice(npad, None)):
        dp, fp = d[sl], f[sl]
        c = fp > 0.03
        if c.sum() >= 4:
            p90 = float(np.percentile(dp[c], 90))
            p10 = float(np.percentile(dp[c], 10))
            lag = c & (dp < 0.85 * p90) if p90 >= 0.045 else np.zeros_like(c)
            lag_frac = float(fp[lag].sum() / (fp[c].sum() + 1e-6))
            cv = float(dp[c].std() / (dp[c].mean() + 0.02))
            pad_lags.append(lag_frac)
            pad_p90.append(p90)
            pad_p10.append(p10)
            pad_fn_sum.append(float(fp[c].sum()))
            pad_shear_cv.append(cv)
        else:
            pad_lags.append(0.0)
            pad_p90.append(0.0)
            pad_p10.append(0.0)
            pad_fn_sum.append(0.0)
            pad_shear_cv.append(0.0)

    tac_lag_max = max(pad_lags)
    tac_lag_mean = 0.5 * sum(pad_lags)
    tac_p90_max = max(pad_p90)
    tac_p10_min = min(pad_p10)
    tac_spread = max(pad_p90[0] - pad_p10[0], pad_p90[1] - pad_p10[1]) / (tac_p90_max + 0.03)
    tac_cv_max = max(pad_shear_cv)
    tac_load_norm = sum(pad_fn_sum) / max(2.0 * grip_cmd, 1.0)
    tac_asym = abs(pad_fn_sum[0] - pad_fn_sum[1]) / (sum(pad_fn_sum) + 1.0)
    grip_norm = max(0.25 * grip_cmd, 0.5)

    df_dt = (fw_lpf - fw_prev) * SAMPLE_HZ / 100.0
    ratio = fw_lpf / max(2.0 * grip_cmd, 1.0)
    tac_score = 0.70 * tac_lag_max + 0.30 * min(1.0, tac_cv_max)
    df_neg = max(0.0, -(fw_lpf - fw_prev) * SAMPLE_HZ)
    whp_norm = (abs(fw_bpf) + 0.015 * df_neg) / max(fmax_lpf, 3.0)
    ema_vib_ratio = vib_ema / max(abs(fw_lpf), 2.0)

    feat15 = np.array([
        tac_lag_max,                           # 0
        tac_lag_mean,                          # 1
        tac_p90_max / grip_norm,               # 2
        tac_p10_min / grip_norm,               # 3
        tac_spread,                            # 4
        tac_cv_max,                            # 5
        tac_load_norm,                         # 6
        tac_asym,                              # 7
        fw_lpf / max(grip_cmd, 1.0),           # 8
        df_dt / max(grip_cmd, 1.0),            # 9
        abs(fw_bpf) / max(fmax_lpf, 3.0),      # 10
        grip_cmd / 50.0,                       # 11
        (fw_raw - fw_lpf) / max(fmax_lpf, 3.0),# 12
        ema_vib_ratio,                         # 13
        df_neg / max(fmax_lpf * 100.0, 200.0), # 14
    ], dtype=np.float32)
    return feat15, tac_score, whp_norm, ratio, ema_vib_ratio


def simulate_pull(ep: dict[str, Any], *, vs_stribeck: float = 0.015, sigma_w: float = 0.05,
                  open_to: float = 0.06, settle: float = 0.18, collect_seq: bool = True) -> dict[str, Any]:
    """Run one physically randomized open-loop pull episode."""
    gripper, task = ep["gripper"], ep["task"]
    grip, v, ta = float(ep["grip"]), float(ep["v"]), float(ep["ta"])
    G, P = GRIPPERS[gripper], TASKS[task]
    mu_s = G["mu"] * P["mu_scale"] * float(ep["mu_rand"])
    stribeck_ratio = float(ep["stribeck_ratio"])
    mu_k = mu_s * stribeck_ratio
    mass = P["mass"] * float(ep["mass_scale"])
    k_scale = float(ep["k_scale"])
    dome_scale = float(ep["dome_scale"])
    delay_ms = int(ep["sensor_delay_ms"])

    m = mujoco.MjModel.from_xml_string(build_xml(
        G, P, mu_s, dome_scale=dome_scale, k_scale=k_scale,
        mass_scale=float(ep["mass_scale"]), z_offset=float(ep["z_offset"]), x_offset=float(ep["x_offset"]),
    ))
    d = mujoco.MjData(m)
    rng = np.random.default_rng(int(ep["seed"]) + 17)

    jid = lambda n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
    vid = lambda n: m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
    qdx, vdx, qhx, vhx = jid("dx"), vid("dx"), jid("hx"), vid("hx")
    npad = G["nx"] * G["ny"]
    NT = 2 * npad
    names = [f"t{s}{i}" for s in "ul" for i in range(npad)]
    qtt = np.array([jid("tt" + n[1:]) for n in names])
    vtt = np.array([vid("tt" + n[1:]) for n in names])
    tax_gids = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "g" + n[1:]) for n in names])
    gid2tax = {int(g): k for k, g in enumerate(tax_gids)}
    sens_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "ft_f")]
    loss_disp = min(0.015, (G["nx"] - 1) / 2 * G["pitch"] + P["handle_hx"] - 0.001)
    kt = G["kt"] * k_scale

    sos_lpf = butter(2, 30.0, fs=SAMPLE_HZ, output="sos")
    sos_bpf = butter(2, [35.0, 220.0], btype="bandpass", fs=SAMPLE_HZ, output="sos")
    zi_lpf, zi_bpf = None, None
    fw_prev = fmax_lpf = vib_ema = 0.0

    # Sensor latency FIFO queue (0..3 ms)
    delay_q: deque[tuple[np.ndarray, np.ndarray, float]] = deque(maxlen=delay_ms + 1)

    dt = m.opt.timestep
    sub = int(round(1.0 / (SAMPLE_HZ * dt)))
    t_pull0 = settle
    t_end = settle + ta + open_to / v + 0.18
    gt = dict(t_first=None, t_inc=None, t_gross=None, t_loss=None, t_open=None)
    fn = np.zeros(NT)
    ft = np.zeros(NT)
    x_hand0 = d.qpos[qhx]
    step = 0

    seq_feats, seq_slip, seq_t = [], [], []
    scores_tac, scores_whp, scores_wdrop, scores_ratio, scores_ema_vib = [], [], [], [], []

    while d.time < t_end:
        t = d.time
        tp = max(0.0, t - t_pull0)
        s = v * (tp * tp / (2.0 * ta)) if tp < ta else v * (tp - ta / 2.0)
        d.ctrl[0] = x_hand0 + s
        d.ctrl[1] = d.ctrl[2] = grip

        if stribeck_ratio < 0.999 and t > t_pull0:
            vrel_all = np.abs(d.qvel[vhx] + d.qvel[vtt] - d.qvel[vdx])
            m.geom_friction[tax_gids, 0] = mu_k + (mu_s - mu_k) * np.exp(-((vrel_all / vs_stribeck) ** 2))

        x = d.qpos[qdx]
        fc = P["catch"] * max(0.0, 1.0 - x / P["catch_d"]) if P["prof"] == "lin" else P["catch"] * math.exp(-x / P["catch_d"])
        d.qfrc_applied[vdx] = -fc - (mass * 9.81 if P["gravity"] else 0.0)
        mujoco.mj_step(m, d)
        step += 1
        if step % sub:
            continue

        t = d.time
        fn[:] = 0.0
        ft[:] = 0.0
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            k = gid2tax.get(c.geom1, gid2tax.get(c.geom2))
            if k is not None:
                mujoco.mj_contactForce(m, d, i, f6)
                fw = c.frame.reshape(3, 3).T @ f6[:3]
                fn[k] += f6[0]
                ft[k] += abs(fw[0])

        vrel = d.qvel[vhx] + d.qvel[vtt] - d.qvel[vdx]
        delta = d.qpos[qtt].copy()
        incon = fn > 0.01
        mu_cur = m.geom_friction[tax_gids, 0] if stribeck_ratio < 0.999 else mu_s
        util = np.where(incon, ft / (mu_cur * np.maximum(fn, 1e-9)), 0.0)
        slipping = incon & (np.abs(vrel) > 1e-3) & (util > 0.95)
        load = fn.sum()
        slip_frac = float(fn[slipping].sum() / load) if load > 0 else 1.0

        # Sensor noise + drift + bias + latency
        t_el = max(0.0, t - t_pull0)
        fw_meas = float(d.sensordata[sens_adr] + ep["wrist_bias"] + ep["wrist_drift"] * t_el + sigma_w * rng.standard_normal())
        delay_q.append((fn.copy(), np.abs(kt * delta), fw_meas))
        fn_obs, shear_obs, fw_raw = delay_q[0]

        if zi_lpf is None:
            zi_lpf = sosfilt_zi(sos_lpf) * fw_raw
            zi_bpf = sosfilt_zi(sos_bpf) * fw_raw
        fw_lpf_a, zi_lpf = sosfilt(sos_lpf, [fw_raw], zi=zi_lpf)
        fw_bpf_a, zi_bpf = sosfilt(sos_bpf, [fw_raw], zi=zi_bpf)
        fw_lpf = float(fw_lpf_a[0])
        fw_bpf = float(fw_bpf_a[0])
        # 12 ms EMA of 35-220 Hz bandpass wrist force (alpha=0.08 at 1 kHz -> tau=12.5 ms)
        vib_ema = 0.92 * vib_ema + 0.08 * abs(fw_bpf)

        active = t > t_pull0 + 0.005
        rel_disp = float((d.qpos[qhx] - x_hand0) - d.qpos[qdx])
        if active:
            if gt["t_first"] is None and slipping.any():
                gt["t_first"] = t - t_pull0
            if gt["t_inc"] is None and slip_frac >= 0.10:
                gt["t_inc"] = t - t_pull0
            if gt["t_gross"] is None and slip_frac > 0.90:
                gt["t_gross"] = t - t_pull0
            if gt["t_loss"] is None and (rel_disp > loss_disp or load < 0.1 * grip):
                gt["t_loss"] = t - t_pull0
            if gt["t_open"] is None and d.qpos[qdx] >= open_to:
                gt["t_open"] = t - t_pull0

            fmax_lpf = max(fmax_lpf, fw_lpf)
            feat15, tac_score, whp_norm, ratio_score, ema_vib_score = extract_step_features(
                fn_obs, shear_obs, npad, fw_raw, fw_lpf, fw_prev, fw_bpf,
                fmax_lpf, vib_ema, grip, rng, tac_drift_val=ep["tac_drift"] * t_el,
            )
            drop_norm = max(0.0, fmax_lpf - fw_lpf) / max(fmax_lpf, 3.0) if fmax_lpf > 2.0 else 0.0

            scores_tac.append(tac_score)
            scores_whp.append(whp_norm)
            scores_wdrop.append(drop_norm)
            scores_ratio.append(ratio_score / max(G["mu"], 0.1))
            scores_ema_vib.append(ema_vib_score)

            if collect_seq:
                seq_feats.append(feat15)
                seq_slip.append(1.0 if slip_frac >= 0.10 else 0.0)
                seq_t.append(t - t_pull0)

        fw_prev = fw_lpf
        if gt["t_loss"] is not None and t > t_pull0 + gt["t_loss"] + 0.04:
            break
        if gt["t_open"] is not None and t > t_pull0 + gt["t_open"] + 0.03:
            break

    out: dict[str, Any] = {
        **ep,
        "mu_s": mu_s,
        **gt,
        "slipped": gt["t_loss"] is not None,
        "any_taxel_slip": gt["t_first"] is not None,
        "scores_tac": np.asarray(scores_tac, dtype=np.float32),
        "scores_whp": np.asarray(scores_whp, dtype=np.float32),
        "scores_wdrop": np.asarray(scores_wdrop, dtype=np.float32),
        "scores_ratio": np.asarray(scores_ratio, dtype=np.float32),
        "scores_ema_vib": np.asarray(scores_ema_vib, dtype=np.float32),
        "times": np.asarray(seq_t, dtype=np.float32) if collect_seq else np.arange(len(scores_tac), dtype=np.float32) * 0.001 + 0.005,
    }
    if collect_seq:
        out["seq_feats"] = np.asarray(seq_feats, dtype=np.float32)
        out["seq_slip"] = np.asarray(seq_slip, dtype=np.float32)
    return out


def _worker_sim_job(ep: dict[str, Any]) -> dict[str, Any]:
    return simulate_pull(ep)


# ---------------------------------------------------------------------------
# Genuinely Causal Dilated Conv1d Architectures
# ---------------------------------------------------------------------------

class CausalConv1d(nn.Module):
    """Strictly causal 1D convolution with left-only padding and dilation."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int = 1) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class CausalChannelNorm(nn.Module):
    """Per-timestep channel normalization (zero cross-time statistics -> strictly causal)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class TemporalSlipTCN(nn.Module):
    """Single-stream strictly causal dilated 1D TCN (receptive field = 17 ms inside 24 ms window)."""

    def __init__(self, in_ch: int, hidden: int = 64) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            CausalConv1d(in_ch, hidden, kernel_size=5, dilation=1),
            CausalChannelNorm(hidden),
            nn.SiLU(),
            CausalConv1d(hidden, hidden, kernel_size=3, dilation=2),
            CausalChannelNorm(hidden),
            nn.SiLU(),
            CausalConv1d(hidden, hidden, kernel_size=3, dilation=4),
            CausalChannelNorm(hidden),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.transpose(1, 2))  # (B, H, T)
        h_pool = 0.5 * h[:, :, -1] + 0.5 * h.mean(dim=-1)
        return self.head(h_pool).squeeze(-1)


class FiLMTacWristTCN(nn.Module):
    """Dual-stream strictly causal dilated FiLM cross-gated TCN:
    causal wrist load context modulates causal tactile shear channels."""

    def __init__(self, tac_ch: list[int], wri_ch: list[int], hidden: int = 48) -> None:
        super().__init__()
        self.tac_ch = tac_ch
        self.wri_ch = wri_ch
        self.tac_enc = nn.Sequential(
            CausalConv1d(len(tac_ch), hidden, kernel_size=5, dilation=1),
            CausalChannelNorm(hidden),
            nn.SiLU(),
            CausalConv1d(hidden, hidden, kernel_size=3, dilation=2),
            CausalChannelNorm(hidden),
            nn.SiLU(),
            CausalConv1d(hidden, hidden, kernel_size=3, dilation=4),
            CausalChannelNorm(hidden),
            nn.SiLU(),
        )
        self.wri_enc = nn.Sequential(
            CausalConv1d(len(wri_ch), hidden, kernel_size=5, dilation=1),
            CausalChannelNorm(hidden),
            nn.SiLU(),
            CausalConv1d(hidden, hidden, kernel_size=3, dilation=2),
            CausalChannelNorm(hidden),
            nn.SiLU(),
        )
        self.film_gamma = nn.Linear(hidden, hidden)
        self.film_beta = nn.Linear(hidden, hidden)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def encode_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xt = x[:, :, self.tac_ch].transpose(1, 2)
        xw = x[:, :, self.wri_ch].transpose(1, 2)
        ht = self.tac_enc(xt)  # (B, H, T)
        hw_seq = self.wri_enc(xw)  # (B, H, T)
        hw = 0.5 * hw_seq[:, :, -1] + 0.5 * hw_seq.mean(dim=-1)  # (B, H)
        gamma = torch.tanh(self.film_gamma(hw)).unsqueeze(-1)
        beta = self.film_beta(hw).unsqueeze(-1)
        ht_mod = (1.0 + gamma) * ht + beta
        ht_pool = 0.5 * ht_mod[:, :, -1] + 0.5 * ht_mod.mean(dim=-1)
        fused = torch.cat([ht_pool, hw], dim=-1)  # (B, 2H)
        h32 = self.head[:-1](fused)
        logit = self.head[-1](h32).squeeze(-1)
        return h32, logit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, logit = self.encode_features(x)
        return logit


class ProportionalRLPolicy(nn.Module):
    """Cost-aware continuous grip-force modulator with frozen FiLM backbone & p_slip prior."""

    def __init__(self, tac_ch: list[int], wri_ch: list[int], use_prior: bool = True) -> None:
        super().__init__()
        self.backbone = FiLMTacWristTCN(tac_ch, wri_ch, hidden=48)
        self.use_prior = use_prior
        self.ctrl_mlp = nn.Sequential(nn.Linear(32 + 2, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.uniform_(self.ctrl_mlp[-1].weight, -0.02, 0.02)
        nn.init.constant_(self.ctrl_mlp[-1].bias, -0.6 if use_prior else -0.75)
        self.val_head = nn.Sequential(nn.Linear(32 + 2, 32), nn.SiLU(), nn.Linear(32, 1))
        self.log_std = nn.Parameter(torch.tensor([-0.40]))

    def forward_actor_critic(self, x: torch.Tensor, state2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            h32, logit = self.backbone.encode_features(x)
            p_slip = torch.sigmoid(logit)
        z = torch.cat([h32, state2], dim=-1)
        prior = 4.0 * (p_slip - 0.55) if self.use_prior else 0.0
        logit_mu = self.ctrl_mlp(z).squeeze(-1) + prior
        val = self.val_head(z).squeeze(-1)
        return logit_mu, val

    def forward(self, x: torch.Tensor, state2: torch.Tensor) -> torch.Tensor:
        logit_mu, _ = self.forward_actor_critic(x, state2)
        return torch.sigmoid(logit_mu)


# ---------------------------------------------------------------------------
# Strictly Gripper-Disjoint Conformal Calibration & Evaluation
# ---------------------------------------------------------------------------

def _calibrate_threshold(scores_held: list[np.ndarray], target_fpr: float) -> float:
    if not scores_held:
        return 1e9
    max_per_pull = np.array([float(s.max()) if len(s) else 0.0 for s in scores_held], dtype=np.float32)
    n = len(max_per_pull)
    q = min(1.0, max(0.0, math.ceil((1.0 - target_fpr) * (n + 1)) / max(1, n)))
    return float(np.quantile(max_per_pull, min(1.0, q)))


def calibrate_gripper_disjoint(
    val_runs: list[dict[str, Any]], score_key: str, grippers: tuple[str, ...], target_fpr: float
) -> dict[str, float]:
    """Compute conformal threshold per LOGO fold using ONLY held pulls from the 4 non-test grippers."""
    thrs: dict[str, float] = {}
    for hold_g in grippers:
        cal_held = [r[score_key] for r in val_runs if r["gripper"] != hold_g and not r["slipped"]]
        thrs[hold_g] = _calibrate_threshold(cal_held, target_fpr)
    return thrs


def eval_detector_gripper_disjoint(
    test_runs: list[dict[str, Any]], score_key: str, thr_by_fold: dict[str, float]
) -> dict[str, Any]:
    """Evaluate detector on held-out test episodes using strictly gripper-disjoint fold thresholds."""
    slips = [r for r in test_runs if r["slipped"]]
    held_all = [r for r in test_runs if not r["slipped"]]
    held_no_slip = [r for r in test_runs if not r["any_taxel_slip"]]

    warnings, caught = [], 0
    lead_hits = {L: 0 for L in LEAD_MS_GRID}
    y_true_ep, y_score_ep = [], []
    y_true_ns, y_score_ns = [], []

    for r in test_runs:
        sc = r[score_key]
        tm = r["times"]
        thr = thr_by_fold[r["gripper"]]
        if r["slipped"]:
            pre_mask = tm < r["t_loss"]
            pre_max = float(sc[pre_mask].max()) if pre_mask.any() else 0.0
            y_true_ep.append(1)
            y_score_ep.append(pre_max)
            y_true_ns.append(1)
            y_score_ns.append(pre_max)
            hit = np.where(sc > thr)[0]
            if len(hit) > 0:
                t_al = float(tm[int(hit[0])])
                if t_al < r["t_loss"]:
                    w_ms = (r["t_loss"] - t_al) * 1000.0
                    caught += 1
                    warnings.append(w_ms)
                    for L in LEAD_MS_GRID:
                        if w_ms >= L:
                            lead_hits[L] += 1
        else:
            mx = float(sc.max()) if len(sc) else 0.0
            y_true_ep.append(0)
            y_score_ep.append(mx)
            if not r["any_taxel_slip"]:
                y_true_ns.append(0)
                y_score_ns.append(mx)

    fa_all = sum(1 for r in held_all if len(r[score_key]) and float(r[score_key].max()) > thr_by_fold[r["gripper"]])
    fa_ns = sum(1 for r in held_no_slip if len(r[score_key]) and float(r[score_key].max()) > thr_by_fold[r["gripper"]])
    auroc = float(roc_auc_score(y_true_ep, y_score_ep)) if len(set(y_true_ep)) > 1 else 0.5
    auprc = float(average_precision_score(y_true_ep, y_score_ep)) if len(set(y_true_ep)) > 1 else 0.0
    auroc_ns = float(roc_auc_score(y_true_ns, y_score_ns)) if len(set(y_true_ns)) > 1 else 0.5

    n_s = len(slips)
    n_h = len(held_all)
    caught_ci = wilson_ci(caught, n_s)
    fpr_ci = wilson_ci(fa_all, n_h)

    recall_at_lead = {}
    for L in LEAD_MS_GRID:
        ci_lo, ci_hi = wilson_ci(lead_hits[L], n_s)
        recall_at_lead[f"ge_{L}ms"] = {
            "pct": round(100.0 * lead_hits[L] / max(1, n_s), 2),
            "k": lead_hits[L],
            "n": n_s,
            "ci95": [ci_lo, ci_hi],
        }

    return {
        "caught_pct": round(100.0 * caught / max(1, n_s), 2),
        "caught_ci95": [caught_ci[0], caught_ci[1]],
        "n_caught": caught,
        "n_slips": n_s,
        "n_held": n_h,
        "warning_median_ms": round(float(np.median(warnings)), 2) if warnings else 0.0,
        "warning_p10_ms": round(float(np.percentile(warnings, 10)), 2) if warnings else 0.0,
        "warning_p90_ms": round(float(np.percentile(warnings, 90)), 2) if warnings else 0.0,
        "fpr_all_held_pct": round(100.0 * fa_all / max(1, n_h), 2),
        "fpr_all_held_ci95": [fpr_ci[0], fpr_ci[1]],
        "fpr_no_slip_pct": round(100.0 * fa_ns / max(1, len(held_no_slip)), 2) if held_no_slip else 0.0,
        "auroc_preloss": round(auroc, 4),
        "auroc_vs_zeroslip": round(auroc_ns, 4),
        "auprc_preloss": round(auprc, 4),
        "recall_at_lead_ms": recall_at_lead,
        "fold_thresholds": {g: round(float(v), 4) for g, v in thr_by_fold.items()},
    }


def paired_warning_comparison(
    test_runs: list[dict[str, Any]],
    key_a: str, thr_a: dict[str, float],
    key_b: str, thr_b: dict[str, float],
) -> dict[str, Any]:
    """Paired warning-time comparison on the identical subset of failures caught by BOTH A and B."""
    slips = [r for r in test_runs if r["slipped"]]
    wa_list, wb_list = [], []
    n_a_only = n_b_only = 0
    for r in slips:
        tm = r["times"]
        g = r["gripper"]
        ha = np.where(r[key_a] > thr_a[g])[0]
        hb = np.where(r[key_b] > thr_b[g])[0]
        ca = (len(ha) > 0) and (float(tm[int(ha[0])]) < r["t_loss"])
        cb = (len(hb) > 0) and (float(tm[int(hb[0])]) < r["t_loss"])
        if ca and cb:
            wa_list.append((r["t_loss"] - float(tm[int(ha[0])])) * 1000.0)
            wb_list.append((r["t_loss"] - float(tm[int(hb[0])])) * 1000.0)
        elif ca:
            n_a_only += 1
        elif cb:
            n_b_only += 1

    wa = np.asarray(wa_list, dtype=np.float64)
    wb = np.asarray(wb_list, dtype=np.float64)
    diffs = wa - wb  # positive means A warns earlier than B
    if len(diffs) >= 2 and np.any(np.abs(diffs) > 1e-9):
        stat = wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
        p_val = float(stat.pvalue)
    else:
        p_val = 1.0
    ci_lo, ci_hi = bootstrap_median_ci(diffs, n_boot=10000, seed=42)
    return {
        "n_total_slips": len(slips),
        "n_both_caught": int(len(diffs)),
        "n_a_only": int(n_a_only),
        "n_b_only": int(n_b_only),
        "a_median_ms_paired": round(float(np.median(wa)), 2) if len(wa) else 0.0,
        "b_median_ms_paired": round(float(np.median(wb)), 2) if len(wb) else 0.0,
        "median_paired_diff_ms": round(float(np.median(diffs)), 2) if len(diffs) else 0.0,
        "mean_paired_diff_ms": round(float(np.mean(diffs)), 2) if len(diffs) else 0.0,
        "median_diff_ci95_ms": [ci_lo, ci_hi],
        "wilcoxon_p_value": round(p_val, 6) if p_val >= 1e-6 else float(f"{p_val:.3e}"),
    }


# ---------------------------------------------------------------------------
# Supervised TCN Training & Scoring
# ---------------------------------------------------------------------------

def _build_windows_from_runs(runs: list[dict[str, Any]], stride: int = 3) -> tuple[np.ndarray, np.ndarray]:
    X_list, y_list = [], []
    for r in runs:
        feats, labels = r["seq_feats"], r["seq_slip"]
        is_drop = 1.0 if r["slipped"] else 0.0
        if len(feats) < SEQ_WIN:
            continue
        for t in range(SEQ_WIN - 1, len(feats), stride):
            X_list.append(feats[t - SEQ_WIN + 1 : t + 1])
            y_list.append(labels[t] * is_drop)
    if not X_list:
        return np.zeros((0, SEQ_WIN, FEAT_DIM), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return np.asarray(X_list, dtype=np.float32), np.asarray(y_list, dtype=np.float32)


def _train_model(
    model: nn.Module, X: np.ndarray, y: np.ndarray, ch_idx: list[int] | None,
    device: torch.device, seed: int = 0, epochs: int = 12,
) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    X_in = torch.from_numpy(X if ch_idx is None else X[:, :, ch_idx])
    y_t = torch.from_numpy(y)
    pos_w = torch.tensor([min(10.0, max(1.0, float((y == 0).sum()) / max(1.0, float((y == 1).sum()))))], device=device)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(X_in, y_t), batch_size=256, shuffle=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(loader)))
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.binary_cross_entropy_with_logits(model(xb), yb, pos_weight=pos_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
    return model


@torch.no_grad()
def _score_runs(
    model: nn.Module, runs: list[dict[str, Any]], ch_idx: list[int] | None, out_key: str, device: torch.device
) -> None:
    model.eval()
    for r in runs:
        feats = r["seq_feats"]
        T = len(feats)
        if T == 0:
            r[out_key] = np.zeros(0, dtype=np.float32)
            continue
        f_sub = feats if ch_idx is None else feats[:, ch_idx]
        wins = np.zeros((T, SEQ_WIN, f_sub.shape[1]), dtype=np.float32)
        for t in range(T):
            s = max(0, t - SEQ_WIN + 1)
            seg = f_sub[s : t + 1]
            wins[t, -len(seg) :] = seg
            if len(seg) < SEQ_WIN:
                wins[t, : SEQ_WIN - len(seg)] = seg[0]
        probs = [
            torch.sigmoid(model(torch.from_numpy(wins[s0 : s0 + 512]).to(device))).cpu().numpy()
            for s0 in range(0, T, 512)
        ]
        r[out_key] = np.concatenate(probs, axis=0)


# ---------------------------------------------------------------------------
# Closed-Loop Reflex Simulation & Parallel CPU Rollout Workers
# ---------------------------------------------------------------------------

def _cpu_state_dict(mod: nn.Module) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy() for k, v in mod.state_dict().items()}


def _load_cpu_state_dict(mod: nn.Module, sd_np: dict[str, np.ndarray]) -> nn.Module:
    mod.load_state_dict({k: torch.from_numpy(v) for k, v in sd_np.items()})
    mod.eval()
    return mod


def _reflex_worker_eval(job: dict[str, Any]) -> dict[str, Any]:
    """Worker-safe closed-loop reflex evaluator (CPU inference + MuJoCo)."""
    torch.set_num_threads(1)
    r_base = job["ep"]
    mode = job["mode"]
    trig_t = job.get("trig_t", None)
    latency = float(job.get("latency", 0.005))

    ppo_policy = None
    det_model = None
    if mode == "ppo":
        ppo_policy = _load_cpu_state_dict(ProportionalRLPolicy(TAC_CH, WRI_CH, use_prior=True), job["state_dict"])
    elif mode == "p_slip_film":
        det_model = _load_cpu_state_dict(FiLMTacWristTCN(TAC_CH, WRI_CH, hidden=48), job["state_dict"])
    elif mode == "p_slip_concat":
        det_model = _load_cpu_state_dict(TemporalSlipTCN(len(FUSE_CH), hidden=64), job["state_dict"])

    gripper, task = r_base["gripper"], r_base["task"]
    grip0, v, ta = float(r_base["grip"]), float(r_base["v"]), float(r_base["ta"])
    G, P = GRIPPERS[gripper], TASKS[task]
    mu_s = G["mu"] * P["mu_scale"] * float(r_base["mu_rand"])
    stribeck_ratio = float(r_base["stribeck_ratio"])
    mu_k = mu_s * stribeck_ratio
    mass = P["mass"] * float(r_base["mass_scale"])
    k_scale = float(r_base["k_scale"])
    dome_scale = float(r_base["dome_scale"])
    delay_ms = int(r_base["sensor_delay_ms"])

    m = mujoco.MjModel.from_xml_string(build_xml(
        G, P, mu_s, dome_scale=dome_scale, k_scale=k_scale,
        mass_scale=float(r_base["mass_scale"]), z_offset=float(r_base["z_offset"]), x_offset=float(r_base["x_offset"]),
    ))
    d = mujoco.MjData(m)
    rng = np.random.default_rng(int(r_base["seed"]) + 1017)

    jid = lambda n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
    vid = lambda n: m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
    qdx, vdx, qhx, vhx = jid("dx"), vid("dx"), jid("hx"), vid("hx")
    npad = G["nx"] * G["ny"]
    names = [f"t{s}{i}" for s in "ul" for i in range(npad)]
    qtt = np.array([jid("tt" + n[1:]) for n in names])
    vtt = np.array([vid("tt" + n[1:]) for n in names])
    tax_gids = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "g" + n[1:]) for n in names])
    gid2tax = {int(g): k for k, g in enumerate(tax_gids)}
    sens_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "ft_f")]
    loss_disp = min(0.015, (G["nx"] - 1) / 2 * G["pitch"] + P["handle_hx"] - 0.001)
    kt = G["kt"] * k_scale

    dt = m.opt.timestep
    sub = int(round(1.0 / (SAMPLE_HZ * dt)))
    settle, open_to = 0.18, 0.06
    t_end = settle + ta + open_to / v + 0.18
    x_hand0 = d.qpos[qhx]

    grip_cmd = grip_target = grip0
    fmax = float(G["fmax"])
    need_true = float(r_base["need_true"])
    f_crush = max(grip0 * 1.25, min(fmax * 0.94, need_true * 1.55))

    sos_lpf = butter(2, 30.0, fs=SAMPLE_HZ, output="sos")
    sos_bpf = butter(2, [35.0, 220.0], btype="bandpass", fs=SAMPLE_HZ, output="sos")
    zi_lpf = zi_bpf = None
    fw_prev = fmax_lpf = vib_ema = 0.0
    delay_q: deque[tuple[np.ndarray, np.ndarray, float]] = deque(maxlen=delay_ms + 1)
    feat_buf: list[np.ndarray] = []
    fn = np.zeros(2 * npad)
    t_loss = t_open = None
    crushed = False
    excess_impulse = 0.0
    boost_fired = False
    step = 0
    need_live = mode in ("ppo", "p_slip_film", "p_slip_concat")

    while d.time < t_end:
        t = d.time
        tp = max(0.0, t - settle)
        s = v * (tp * tp / (2.0 * ta)) if tp < ta else v * (tp - ta / 2.0)
        d.ctrl[0] = x_hand0 + s
        if stribeck_ratio < 0.999 and t > settle:
            vrel_all = np.abs(d.qvel[vhx] + d.qvel[vtt] - d.qvel[vdx])
            m.geom_friction[tax_gids, 0] = mu_k + (mu_s - mu_k) * np.exp(-((vrel_all / 0.015) ** 2))

        if trig_t is not None and (t - settle) >= trig_t + latency:
            boost_fired = True
            grip_target = fmax if mode == "bang_bang" else min(fmax, grip0 * 1.75)
        grip_cmd += (grip_target - grip_cmd) * dt / G["tau"]
        d.ctrl[1] = d.ctrl[2] = grip_cmd

        x = d.qpos[qdx]
        fc = P["catch"] * max(0.0, 1.0 - x / P["catch_d"]) if P["prof"] == "lin" else P["catch"] * math.exp(-x / P["catch_d"])
        d.qfrc_applied[vdx] = -fc - (mass * 9.81 if P["gravity"] else 0.0)
        mujoco.mj_step(m, d)
        step += 1
        if step % sub:
            continue

        fn[:] = 0.0
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            k = gid2tax.get(c.geom1, gid2tax.get(c.geom2))
            if k is not None:
                mujoco.mj_contactForce(m, d, i, f6)
                fn[k] += f6[0]
        load = fn.sum()
        if grip_cmd > f_crush:
            crushed = True
        if t > settle:
            excess_impulse += max(0.0, grip_cmd - grip0) * 0.001

        rel_disp = float((d.qpos[qhx] - x_hand0) - d.qpos[qdx])
        active = t > settle + 0.005
        if active:
            if t_loss is None and (rel_disp > loss_disp or load < 0.1 * grip0):
                t_loss = t - settle
            if t_open is None and d.qpos[qdx] >= open_to:
                t_open = t - settle

        if need_live:
            t_el = max(0.0, t - settle)
            fw_meas = float(d.sensordata[sens_adr] + r_base["wrist_bias"] + r_base["wrist_drift"] * t_el + 0.05 * rng.standard_normal())
            delay_q.append((fn.copy(), np.abs(kt * d.qpos[qtt]), fw_meas))
            fn_obs, shear_obs, fw_raw = delay_q[0]
            if zi_lpf is None:
                zi_lpf = sosfilt_zi(sos_lpf) * fw_raw
                zi_bpf = sosfilt_zi(sos_bpf) * fw_raw
            fw_lpf_a, zi_lpf = sosfilt(sos_lpf, [fw_raw], zi=zi_lpf)
            fw_bpf_a, zi_bpf = sosfilt(sos_bpf, [fw_raw], zi=zi_bpf)
            fw_lpf = float(fw_lpf_a[0])
            fmax_lpf = max(fmax_lpf, fw_lpf)
            vib_ema = 0.92 * vib_ema + 0.08 * abs(float(fw_bpf_a[0]))
            f15, _, _, _, _ = extract_step_features(
                fn_obs, shear_obs, npad, fw_raw, fw_lpf, fw_prev, float(fw_bpf_a[0]),
                fmax_lpf, vib_ema, grip_cmd, rng, tac_drift_val=r_base["tac_drift"] * t_el,
            )
            fw_prev = fw_lpf
            feat_buf.append(f15)
            if len(feat_buf) > SEQ_WIN:
                feat_buf.pop(0)
            if active and (step // sub) % 5 == 0:
                arr = np.zeros((1, SEQ_WIN, FEAT_DIM), dtype=np.float32)
                arr[0, -len(feat_buf) :] = np.asarray(feat_buf)
                with torch.no_grad():
                    if mode in ("p_slip_film", "p_slip_concat"):
                        assert det_model is not None
                        p_s = float(torch.sigmoid(det_model(torch.from_numpy(arr))).item())
                        u_mult = 1.0 / (1.0 + math.exp(-4.0 * (p_s - 0.55)))
                    else:
                        assert ppo_policy is not None
                        st2 = np.array([[(grip_cmd - grip0) / max(grip0, 1.0), (fmax - grip_cmd) / fmax]], dtype=np.float32)
                        u_mult = float(ppo_policy(torch.from_numpy(arr), torch.from_numpy(st2)).item())
                eff_u = max(0.0, u_mult - 0.30) / 0.70
                if eff_u > 0.05:
                    boost_fired = True
                grip_target = min(fmax, grip0 * (1.0 + 1.55 * eff_u))

        if t_loss is not None and t > settle + t_loss + 0.03:
            break
        if t_open is not None and t > settle + t_open + 0.02:
            break

    opened = t_open is not None and t_loss is None
    return {
        "gripper": gripper,
        "task": task,
        "rescued": bool(opened and not crushed),
        "opened": bool(opened),
        "crushed": bool(crushed),
        "boost_fired": bool(boost_fired),
        "excess_impulse": round(excess_impulse, 4),
    }


def _ppo_rollout_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Worker-safe single PPO episode rollout (stochastic for train, deterministic for val)."""
    torch.set_num_threads(1)
    r_b = job["ep"]
    deterministic = bool(job["deterministic"])
    rollout_seed = int(job["rollout_seed"])
    rl_mod = _load_cpu_state_dict(ProportionalRLPolicy(TAC_CH, WRI_CH, use_prior=True), job["state_dict"])

    gripper, task = r_b["gripper"], r_b["task"]
    grip0, v, ta = float(r_b["grip"]), float(r_b["v"]), float(r_b["ta"])
    G, P = GRIPPERS[gripper], TASKS[task]
    mu_s = G["mu"] * P["mu_scale"] * float(r_b["mu_rand"])
    stribeck_ratio = float(r_b["stribeck_ratio"])
    mu_k = mu_s * stribeck_ratio
    mass = P["mass"] * float(r_b["mass_scale"])
    k_scale = float(r_b["k_scale"])
    delay_ms = int(r_b["sensor_delay_ms"])

    m = mujoco.MjModel.from_xml_string(build_xml(
        G, P, mu_s, dome_scale=float(r_b["dome_scale"]), k_scale=k_scale,
        mass_scale=float(r_b["mass_scale"]), z_offset=float(r_b["z_offset"]), x_offset=float(r_b["x_offset"]),
    ))
    d = mujoco.MjData(m)
    rng_rl = np.random.default_rng(rollout_seed)
    torch.manual_seed(rollout_seed)

    jid = lambda n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
    vid = lambda n: m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
    qdx, vdx, qhx, vhx = jid("dx"), vid("dx"), jid("hx"), vid("hx")
    npad = G["nx"] * G["ny"]
    names = [f"t{s}{i}" for s in "ul" for i in range(npad)]
    qtt = np.array([jid("tt" + n[1:]) for n in names])
    vtt = np.array([vid("tt" + n[1:]) for n in names])
    tax_gids = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "g" + n[1:]) for n in names])
    gid2tax = {int(g): k for k, g in enumerate(tax_gids)}
    sens_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "ft_f")]
    loss_disp = min(0.015, (G["nx"] - 1) / 2 * G["pitch"] + P["handle_hx"] - 0.001)
    kt = G["kt"] * k_scale

    dt = m.opt.timestep
    sub = int(round(1.0 / (SAMPLE_HZ * dt)))
    settle, open_to = 0.18, 0.06
    t_end = settle + ta + open_to / v + 0.18
    x_hand0 = d.qpos[qhx]
    grip_cmd = grip_target = grip0
    fmax = float(G["fmax"])
    f_crush = max(grip0 * 1.25, min(fmax * 0.94, float(r_b["need_true"]) * 1.55))

    sos_lpf = butter(2, 30.0, fs=SAMPLE_HZ, output="sos")
    sos_bpf = butter(2, [35.0, 220.0], btype="bandpass", fs=SAMPLE_HZ, output="sos")
    zi_lpf = zi_bpf = None
    fw_prev = fmax_lpf = vib_ema = prev_dx = 0.0
    delay_q: deque[tuple[np.ndarray, np.ndarray, float]] = deque(maxlen=delay_ms + 1)
    feat_buf: list[np.ndarray] = []
    tr_w, tr_s, tr_a, tr_lp, tr_v, tr_r = [], [], [], [], [], []
    fn = np.zeros(2 * npad)
    t_loss = t_open = None
    crushed = False
    imp_tot = 0.0
    fb_cnt = 0
    step = 0

    while d.time < t_end:
        t = d.time
        tp = max(0.0, t - settle)
        s = v * (tp * tp / (2.0 * ta)) if tp < ta else v * (tp - ta / 2.0)
        d.ctrl[0] = x_hand0 + s
        if stribeck_ratio < 0.999 and t > settle:
            vrel_all = np.abs(d.qvel[vhx] + d.qvel[vtt] - d.qvel[vdx])
            m.geom_friction[tax_gids, 0] = mu_k + (mu_s - mu_k) * np.exp(-((vrel_all / 0.015) ** 2))
        grip_cmd += (grip_target - grip_cmd) * dt / G["tau"]
        d.ctrl[1] = d.ctrl[2] = grip_cmd
        x = d.qpos[qdx]
        fc = P["catch"] * max(0.0, 1.0 - x / P["catch_d"]) if P["prof"] == "lin" else P["catch"] * math.exp(-x / P["catch_d"])
        d.qfrc_applied[vdx] = -fc - (mass * 9.81 if P["gravity"] else 0.0)
        mujoco.mj_step(m, d)
        step += 1
        if step % sub:
            continue

        fn[:] = 0.0
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            k = gid2tax.get(c.geom1, gid2tax.get(c.geom2))
            if k is not None:
                mujoco.mj_contactForce(m, d, i, f6)
                fn[k] += f6[0]
        load = fn.sum()
        if grip_cmd > f_crush:
            crushed = True
        if t > settle:
            imp_tot += max(0.0, grip_cmd - grip0) * 0.001
        rel_disp = float((d.qpos[qhx] - x_hand0) - d.qpos[qdx])
        active = t > settle + 0.005
        if active:
            if t_loss is None and (rel_disp > loss_disp or load < 0.1 * grip0):
                t_loss = t - settle
            if t_open is None and d.qpos[qdx] >= open_to:
                t_open = t - settle

        t_el = max(0.0, t - settle)
        fw_meas = float(d.sensordata[sens_adr] + r_b["wrist_bias"] + r_b["wrist_drift"] * t_el + 0.05 * rng_rl.standard_normal())
        delay_q.append((fn.copy(), np.abs(kt * d.qpos[qtt]), fw_meas))
        fn_obs, shear_obs, fw_raw = delay_q[0]
        if zi_lpf is None:
            zi_lpf = sosfilt_zi(sos_lpf) * fw_raw
            zi_bpf = sosfilt_zi(sos_bpf) * fw_raw
        fw_lpf_a, zi_lpf = sosfilt(sos_lpf, [fw_raw], zi=zi_lpf)
        fw_bpf_a, zi_bpf = sosfilt(sos_bpf, [fw_raw], zi=zi_bpf)
        fw_lpf = float(fw_lpf_a[0])
        fmax_lpf = max(fmax_lpf, fw_lpf)
        vib_ema = 0.92 * vib_ema + 0.08 * abs(float(fw_bpf_a[0]))
        f15, _, _, _, _ = extract_step_features(
            fn_obs, shear_obs, npad, fw_raw, fw_lpf, fw_prev, float(fw_bpf_a[0]),
            fmax_lpf, vib_ema, grip_cmd, rng_rl, tac_drift_val=r_b["tac_drift"] * t_el,
        )
        fw_prev = fw_lpf
        feat_buf.append(f15)
        if len(feat_buf) > SEQ_WIN:
            feat_buf.pop(0)
        if active and (step // sub) % 5 == 0:
            arr = np.zeros((1, SEQ_WIN, FEAT_DIM), dtype=np.float32)
            arr[0, -len(feat_buf) :] = np.asarray(feat_buf)
            st2 = np.array([[(grip_cmd - grip0) / max(grip0, 1.0), (fmax - grip_cmd) / fmax]], dtype=np.float32)
            with torch.no_grad():
                mu_a, val_a = rl_mod.forward_actor_critic(torch.from_numpy(arr), torch.from_numpy(st2))
                if deterministic:
                    act_val = float(mu_a.item())
                    lp_val = 0.0
                else:
                    std_a = torch.exp(torch.clamp(rl_mod.log_std, -2.0, -0.15))
                    dist = torch.distributions.Normal(mu_a, std_a)
                    act_s = dist.sample()
                    act_val = float(act_s.item())
                    lp_val = float(dist.log_prob(act_s).item())
            u_mult = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, act_val))))
            eff_u = max(0.0, u_mult - 0.30) / 0.70
            grip_target = min(fmax, grip0 * (1.0 + 1.55 * eff_u))
            prog = max(0.0, float(d.qpos[qdx]) - prev_dx) / open_to
            prev_dx = float(d.qpos[qdx])
            fb_pen = 0.12 * eff_u if not r_b["slipped"] else 0.0
            if (not r_b["slipped"]) and eff_u > 0.05:
                fb_cnt = 1
            step_rew = 0.8 * prog - 0.002 * max(0.0, grip_cmd - grip0) - (0.15 if crushed else 0.0) - fb_pen
            if not deterministic:
                tr_w.append(arr[0])
                tr_s.append(st2[0])
                tr_a.append(act_val)
                tr_lp.append(lp_val)
                tr_v.append(float(val_a.item()))
                tr_r.append(step_rew)
        if t_loss is not None and t > settle + t_loss + 0.02:
            break
        if t_open is not None and t > settle + t_open + 0.02:
            break

    opened = t_open is not None and t_loss is None
    utility = (1.0 if (opened and not crushed) else 0.0) - 1.2 * float(crushed) - 0.20 * fb_cnt - 0.04 * imp_tot
    if deterministic:
        return {"utility": utility, "rescued": bool(opened and not crushed), "crushed": bool(crushed), "fb": fb_cnt}

    if tr_r:
        if r_b["slipped"]:
            term_r = (5.0 if (opened and not crushed) else (-2.0 if not opened else 0.5)) - (3.5 if crushed else 0.0)
        else:
            term_r = (1.4 if (opened and not crushed and not fb_cnt) else (0.4 if opened and not crushed else -1.0)) - (3.5 if crushed else 0.0)
        tr_r[-1] += term_r
        T_rl = len(tr_r)
        adv = np.zeros(T_rl, dtype=np.float32)
        ret = np.zeros(T_rl, dtype=np.float32)
        vals = np.array(tr_v + [0.0], dtype=np.float32)
        gae = 0.0
        for ti in reversed(range(T_rl)):
            delta = tr_r[ti] + 0.98 * vals[ti + 1] - vals[ti]
            gae = delta + 0.98 * 0.95 * gae
            adv[ti] = gae
            ret[ti] = adv[ti] + vals[ti]
        return {
            "utility": utility,
            "wins": np.asarray(tr_w, dtype=np.float32),
            "sts": np.asarray(tr_s, dtype=np.float32),
            "acts": np.asarray(tr_a, dtype=np.float32),
            "lps": np.asarray(tr_lp, dtype=np.float32),
            "advs": adv,
            "rets": ret,
        }
    return {"utility": utility, "wins": None}


def _strip_ep_for_worker(r: dict[str, Any]) -> dict[str, Any]:
    """Keep only lightweight episode metadata needed for closed-loop MuJoCo simulation."""
    keys = (
        "gripper", "task", "sf", "grip", "v", "ta", "mass_scale", "mu_rand",
        "stribeck_base", "stribeck_ratio", "k_scale", "dome_scale",
        "z_offset", "x_offset", "sensor_delay_ms", "wrist_drift", "wrist_bias",
        "tac_drift", "need_true", "seed", "slipped",
    )
    return {k: r[k] for k in keys if k in r}


def _train_ppo_policy_parallel(
    train_runs: list[dict[str, Any]],
    val_runs: list[dict[str, Any]],
    film_backbone: FiLMTacWristTCN,
    device: torch.device,
    pool: mp.pool.Pool,
    *,
    n_iters: int,
    seed: int,
    smoke: bool = False,
) -> tuple[ProportionalRLPolicy, float]:
    """Train one Cost-Aware PPO policy with parallel rollouts & strictly separate Val checkpoint selection."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    rl_mod = ProportionalRLPolicy(TAC_CH, WRI_CH, use_prior=True).to(device)
    rl_mod.backbone.load_state_dict(film_backbone.state_dict())
    ppo_opt = torch.optim.AdamW(
        list(rl_mod.ctrl_mlp.parameters()) + list(rl_mod.val_head.parameters()) + [rl_mod.log_std],
        lr=2e-3, weight_decay=1e-4,
    )
    ppo_sched = torch.optim.lr_scheduler.CosineAnnealingLR(ppo_opt, T_max=max(1, n_iters))

    def _feasible(r: dict[str, Any]) -> bool:
        return r["slipped"] and float(r["need_true"]) * 1.25 < GRIPPERS[r["gripper"]]["fmax"]

    def _safe_held(r: dict[str, Any]) -> bool:
        return (not r["slipped"]) and float(r["grip"]) < 0.78 * GRIPPERS[r["gripper"]]["fmax"]

    tr_slips = [_strip_ep_for_worker(r) for r in train_runs if _feasible(r)]
    tr_held = [_strip_ep_for_worker(r) for r in train_runs if _safe_held(r)]
    va_slips = [_strip_ep_for_worker(r) for r in val_runs if _feasible(r)]
    va_held = [_strip_ep_for_worker(r) for r in val_runs if _safe_held(r)]

    n_tr_each = 3 if smoke else 8
    n_va_each = 3 if smoke else 8
    val_pool = va_slips[:n_va_each] + va_held[:n_va_each]

    best_val_util = -1e9
    best_state = {k: v.detach().cpu().clone() for k, v in rl_mod.state_dict().items()}

    # Evaluate initial (iteration 0) policy on validation split
    if val_pool:
        sd0 = _cpu_state_dict(rl_mod)
        v_jobs = [dict(ep=ep, state_dict=sd0, deterministic=True, rollout_seed=seed + 9000 + i) for i, ep in enumerate(val_pool)]
        v_outs = pool.map(_ppo_rollout_worker, v_jobs)
        best_val_util = float(np.mean([o["utility"] for o in v_outs]))

    for ppo_it in range(n_iters):
        # Sample balanced minibatch of training episodes from the 4 non-test grippers
        s_idx = rng.choice(len(tr_slips), size=min(n_tr_each, len(tr_slips)), replace=False) if tr_slips else []
        h_idx = rng.choice(len(tr_held), size=min(n_tr_each, len(tr_held)), replace=False) if tr_held else []
        batch_eps = [tr_slips[i] for i in s_idx] + [tr_held[i] for i in h_idx]
        if not batch_eps:
            break

        sd_cur = _cpu_state_dict(rl_mod)
        t_jobs = [
            dict(ep=ep, state_dict=sd_cur, deterministic=False, rollout_seed=seed * 100 + ppo_it * 31 + i)
            for i, ep in enumerate(batch_eps)
        ]
        rollouts = pool.map(_ppo_rollout_worker, t_jobs)

        valid = [o for o in rollouts if o.get("wins") is not None and len(o["wins"]) > 0]
        if valid:
            rl_mod.train()
            W_t = torch.from_numpy(np.concatenate([o["wins"] for o in valid], axis=0))
            S_t = torch.from_numpy(np.concatenate([o["sts"] for o in valid], axis=0))
            A_t = torch.from_numpy(np.concatenate([o["acts"] for o in valid], axis=0))
            LP_t = torch.from_numpy(np.concatenate([o["lps"] for o in valid], axis=0))
            ADV_t = torch.from_numpy(np.concatenate([o["advs"] for o in valid], axis=0))
            RET_t = torch.from_numpy(np.concatenate([o["rets"] for o in valid], axis=0))
            ADV_t = (ADV_t - ADV_t.mean()) / (ADV_t.std() + 1e-6)
            for _ in range(4):
                perm = torch.randperm(len(W_t))
                for s0 in range(0, len(W_t), 256):
                    idx = perm[s0 : s0 + 256]
                    mu_a, val_a = rl_mod.forward_actor_critic(W_t[idx].to(device), S_t[idx].to(device))
                    std_a = torch.exp(torch.clamp(rl_mod.log_std, -2.0, -0.15))
                    dist = torch.distributions.Normal(mu_a, std_a)
                    ratio = torch.exp(dist.log_prob(A_t[idx].to(device)) - LP_t[idx].to(device))
                    adv_b = ADV_t[idx].to(device)
                    loss = (
                        -torch.min(ratio * adv_b, torch.clamp(ratio, 0.8, 1.2) * adv_b).mean()
                        + 0.5 * F.mse_loss(val_a, RET_t[idx].to(device))
                        - 0.005 * dist.entropy().mean()
                    )
                    ppo_opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(rl_mod.parameters(), 1.0)
                    ppo_opt.step()

        # Strictly separate validation split checkpoint selection (every 2 iters and final iter)
        if val_pool and ((ppo_it + 1) % 2 == 0 or ppo_it == n_iters - 1):
            sd_val = _cpu_state_dict(rl_mod)
            v_jobs = [dict(ep=ep, state_dict=sd_val, deterministic=True, rollout_seed=seed + 9000 + i) for i, ep in enumerate(val_pool)]
            v_outs = pool.map(_ppo_rollout_worker, v_jobs)
            cur_val_u = float(np.mean([o["utility"] for o in v_outs]))
            if cur_val_u > best_val_util:
                best_val_util = cur_val_u
                best_state = {k: v.detach().cpu().clone() for k, v in rl_mod.state_dict().items()}
        ppo_sched.step()

    rl_mod.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    rl_mod.eval()
    return rl_mod, round(best_val_util, 4)


# ---------------------------------------------------------------------------
# Stage [5/5]: Zero-Shot 1-DoF -> 3D 4-DoF Multi-Axis MuJoCo Validation
# ---------------------------------------------------------------------------

def _taxel_pad_3d(side: str, sign: float) -> str:
    lines = []
    for ix, zo in enumerate(np.linspace(-0.012, 0.012, 4)):
        for iy, xo in enumerate(np.linspace(-0.010, 0.010, 4)):
            r2 = (zo / 0.012) ** 2 + (xo / 0.010) ** 2
            dome = 0.0008 * (1.0 - 0.5 * r2)
            y_pos = -sign * (0.009 + dome)
            lines.append(
                f'<geom name="g_tax_{side}_{ix}_{iy}" type="box" pos="{xo:.5f} {y_pos:.5f} {zo:.5f}" '
                f'size="0.0030 0.0025 0.0032" condim="3" solref="0.008 1" solimp="0.90 0.98 0.002" friction="0.85 0.005 0.0001"/>'
            )
    return "\n".join(lines)


def _build_3d_xml(task: str, mass: float, mu: float) -> str:
    lp, rp = _taxel_pad_3d("L", -1.0), _taxel_pad_3d("R", 1.0)
    if task == "compliant_lift_3d":
        obj = f"""
        <body name="obj" pos="0 0 0.030">
          <inertial pos="0 0 0" mass="{mass}" diaginertia="2e-4 2e-4 2e-4"/>
          <freejoint name="obj_free"/>
          <geom name="obj_geom" type="box" size="0.024 0.022 0.030" condim="3" priority="1" friction="{mu} 0.005 0.0001"/>
        </body>"""
    else:
        obj = f"""
        <body name="obj" pos="0 0 0.045">
          <inertial pos="0 0 0" mass="{mass}" diaginertia="5e-4 5e-4 5e-4"/>
          <joint name="obj_slide" type="slide" axis="1 0 0" damping="12.0" frictionloss="3.5" range="-0.005 0.22"/>
          <geom name="obj_geom" type="box" pos="0 0 0.015" size="0.024 0.020 0.026" condim="3" priority="1" friction="{mu} 0.005 0.0001"/>
        </body>"""
    return f"""<mujoco model="{task}">
  <option timestep="0.001" integrator="implicitfast" impratio="20" noslip_iterations="6"/>
  <worldbody>
    <geom name="table" type="plane" size="1 1 0.1" condim="3" friction="0.7 0.005 0.0001"/>
    <body name="ee_mount" pos="0 0 0.032">
      <inertial pos="0 0 0.06" mass="0.8" diaginertia="0.002 0.002 0.002"/>
      <joint name="ee_x" type="slide" axis="1 0 0" damping="65" range="-0.35 0.35"/>
      <joint name="ee_y" type="slide" axis="0 1 0" damping="65" range="-0.35 0.35"/>
      <joint name="ee_z" type="slide" axis="0 0 1" damping="65" range="0.005 0.38"/>
      <site name="wrist_ft" pos="0 0 0.045"/>
      <body name="finger_L" pos="0 -0.044 0.008">
        <inertial pos="0 0 0" mass="0.15" diaginertia="1e-4 1e-4 1e-4"/>
        <joint name="grip_L" type="slide" axis="0 1 0" damping="45.0" range="-0.012 0.030" limited="true"/>
        <geom type="box" pos="0 -0.002 0.008" size="0.014 0.006 0.026" condim="3"/>
        {lp}
      </body>
      <body name="finger_R" pos="0 0.044 0.008">
        <inertial pos="0 0 0" mass="0.15" diaginertia="1e-4 1e-4 1e-4"/>
        <joint name="grip_R" type="slide" axis="0 -1 0" damping="45.0" range="-0.012 0.030" limited="true"/>
        <geom type="box" pos="0 0.002 0.008" size="0.014 0.006 0.026" condim="3"/>
        {rp}
      </body>
    </body>
    {obj}
  </worldbody>
  <actuator>
    <position name="act_x" joint="ee_x" kp="1800" ctrlrange="-0.35 0.35"/>
    <position name="act_y" joint="ee_y" kp="1800" ctrlrange="-0.35 0.35"/>
    <position name="act_z" joint="ee_z" kp="1800" ctrlrange="0.005 0.38"/>
    <position name="act_grip_L" joint="grip_L" kp="3000" ctrlrange="-0.012 0.030"/>
    <position name="act_grip_R" joint="grip_R" kp="3000" ctrlrange="-0.012 0.030"/>
  </actuator>
  <sensor>
    <force name="wf" site="wrist_ft"/>
    <torque name="wt" site="wrist_ft"/>
  </sensor>
</mujoco>"""


def run_3d_validation(
    ppo_ensemble: list[ProportionalRLPolicy],
    film_ensemble: list[FiLMTacWristTCN],
    device: torch.device,
    smoke: bool = False,
) -> dict[str, Any]:
    """Evaluate zero-shot 1-DoF -> 3D 4-DoF PPO policy transfer alongside Open-Loop,
    Bang-Bang, and Bounded Proportional Reflex across >= 60 episodes (80 in full mode)."""
    n_eps = 12 if smoke else 80
    rng = np.random.default_rng(777)
    ep_records = []

    for mod in ppo_ensemble:
        mod.eval()
    for mod in film_ensemble:
        mod.eval()

    ctrl_modes = ("open_loop", "bang_bang", "bounded_reflex", "ppo_zero_shot_3d")

    for ei in range(n_eps):
        task = "compliant_lift_3d" if ei % 2 == 0 else "friction_pull_3d"
        mu = float(rng.uniform(0.32, 0.85))
        mass = float(rng.uniform(0.45, 0.85)) if task == "compliant_lift_3d" else float(rng.uniform(1.0, 1.8))
        sf = float(rng.choice([0.55, 0.80, 1.25, 1.85]))
        f_crush = 36.0
        grip_pos_base = min(0.0140, 0.0104 + 0.0010 * sf / max(mu, 0.35))
        rec: dict[str, Any] = {"task": task, "mu": round(mu, 3), "mass": round(mass, 3), "sf": sf}

        for ctrl_mode in ctrl_modes:
            m = mujoco.MjModel.from_xml_string(_build_3d_xml(task, mass, mu))
            d = mujoco.MjData(m)
            tids = [
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"g_tax_{s}_{ix}_{iy}")
                for s in ("L", "R") for ix in range(4) for iy in range(4)
            ]
            tset = {int(g): k for k, g in enumerate(tids)}
            wf_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "wf")]
            obj_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
            ee_z_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ee_z")

            sos_lpf = butter(2, 30.0, fs=SAMPLE_HZ, output="sos")
            sos_bpf = butter(2, [35.0, 220.0], btype="bandpass", fs=SAMPLE_HZ, output="sos")
            zi_lpf = zi_bpf = None
            fw_prev = fmax_lpf = vib_ema = 0.0
            feat_buf: list[np.ndarray] = []
            rng_ep = np.random.default_rng(77700 + ei)

            d.ctrl[2] = 0.005 if task == "compliant_lift_3d" else 0.015
            grip_cmd = grip_pos_base
            crushed = False
            boost_fired = False
            tac_max = wrist_max = film_max = 0.0
            any_slip = False
            fn_base = 8.0
            fw_tare = None

            # 60 control steps x 30 ms (30 x 1 ms substeps) = 1.8 s episode at native 1 kHz feature rate
            for st in range(60):
                d.ctrl[0] = 0.0 if task == "compliant_lift_3d" else max(0.0, (st - 15) * 0.0032)
                d.ctrl[2] = (0.005 + max(0.0, (st - 15) * 0.0032)) if task == "compliant_lift_3d" else 0.015
                d.ctrl[3] = d.ctrl[4] = grip_cmd

                for sub_i in range(30):
                    mujoco.mj_step(m, d)
                    if ctrl_mode in ("open_loop", "ppo_zero_shot_3d") or sub_i == 29:
                        fn_t = np.zeros(32)
                        ft_t = np.zeros(32)
                        f6 = np.zeros(6)
                        for ci in range(d.ncon):
                            c = d.contact[ci]
                            k = tset.get(c.geom1, tset.get(c.geom2))
                            if k is not None:
                                mujoco.mj_contactForce(m, d, ci, f6)
                                fn_t[k] += f6[0]
                                ft_t[k] += math.hypot(f6[1], f6[2])
                        tot_fn = float(fn_t.sum())
                        if tot_fn > f_crush:
                            crushed = True
                        if st == 14 and sub_i == 29:
                            fn_base = max(0.5 * tot_fn, 4.0)
                            fw_tare = d.sensordata[wf_adr : wf_adr + 3].copy()

                        # Build exact 15-D feature vector at 1 kHz for zero-shot 1-DoF FiLM & PPO
                        if ctrl_mode in ("open_loop", "ppo_zero_shot_3d"):
                            wf_vec = d.sensordata[wf_adr : wf_adr + 3]
                            if fw_tare is not None:
                                wf_net = wf_vec - fw_tare
                            else:
                                wf_net = np.zeros(3)
                            fw_raw = float(abs(wf_net[2]) if task == "compliant_lift_3d" else abs(wf_net[0]))
                            if zi_lpf is None:
                                zi_lpf = sosfilt_zi(sos_lpf) * fw_raw
                                zi_bpf = sosfilt_zi(sos_bpf) * fw_raw
                            fw_lpf_a, zi_lpf = sosfilt(sos_lpf, [fw_raw], zi=zi_lpf)
                            fw_bpf_a, zi_bpf = sosfilt(sos_bpf, [fw_raw], zi=zi_bpf)
                            fw_lpf = float(fw_lpf_a[0])
                            fmax_lpf = max(fmax_lpf, fw_lpf)
                            vib_ema = 0.92 * vib_ema + 0.08 * abs(float(fw_bpf_a[0]))
                            grip_est = max(0.5 * tot_fn, fn_base)
                            f15, _, _, _, _ = extract_step_features(
                                fn_t, ft_t, 16, fw_raw, fw_lpf, fw_prev, float(fw_bpf_a[0]),
                                fmax_lpf, vib_ema, grip_est, rng_ep,
                            )
                            fw_prev = fw_lpf
                            feat_buf.append(f15)
                            if len(feat_buf) > SEQ_WIN:
                                feat_buf.pop(0)

                incon = fn_t > 0.03
                util = np.where(incon, ft_t / (mu * np.maximum(fn_t, 1e-6)), 0.0)
                slip_frac = float(fn_t[util > 0.90].sum() / max(tot_fn, 1e-6)) if incon.any() else 1.0
                if st >= 15 and slip_frac > 0.10:
                    any_slip = True
                wf = float(np.linalg.norm(d.sensordata[wf_adr : wf_adr + 3]))
                w_sc = float(wf / max(tot_fn, 1.0))

                if ctrl_mode == "open_loop" and 15 <= st < 52:
                    tac_max = max(tac_max, slip_frac)
                    wrist_max = max(wrist_max, w_sc)
                    if len(feat_buf) >= 4:
                        arr = np.zeros((1, SEQ_WIN, FEAT_DIM), dtype=np.float32)
                        arr[0, -len(feat_buf) :] = np.asarray(feat_buf)
                        xt = torch.from_numpy(arr).to(device)
                        with torch.no_grad():
                            p_film = float(np.mean([torch.sigmoid(fm(xt)).item() for fm in film_ensemble]))
                        film_max = max(film_max, p_film)

                if st >= 18:
                    if ctrl_mode == "bang_bang" and slip_frac > 0.35:
                        boost_fired = True
                        grip_cmd = 0.0210
                    elif ctrl_mode == "bounded_reflex" and (0.65 * slip_frac + 0.35 * min(1.0, w_sc) > 0.48):
                        boost_fired = True
                        grip_cmd = min(0.0150, grip_cmd + 0.0011)
                    elif ctrl_mode == "ppo_zero_shot_3d" and len(feat_buf) >= 4:
                        arr = np.zeros((1, SEQ_WIN, FEAT_DIM), dtype=np.float32)
                        arr[0, -len(feat_buf) :] = np.asarray(feat_buf)
                        grip_cur_N = max(0.5 * tot_fn, fn_base)
                        st2 = np.array([[
                            max(0.0, (grip_cur_N - fn_base) / max(fn_base, 1.0)),
                            max(0.0, (f_crush * 0.5 - grip_cur_N) / (f_crush * 0.5)),
                        ]], dtype=np.float32)
                        xt = torch.from_numpy(arr).to(device)
                        s2t = torch.from_numpy(st2).to(device)
                        with torch.no_grad():
                            u_mult = float(np.mean([pm(xt, s2t).item() for pm in ppo_ensemble]))
                        eff_u = max(0.0, u_mult - 0.30) / 0.70
                        if eff_u > 0.05:
                            boost_fired = True
                        # Map 1-DoF continuous reflex output [0, 1] to 3D bounded position target (monotonic hold)
                        grip_target_3d = min(0.0150, grip_pos_base + 0.0046 * eff_u)
                        grip_cmd = max(grip_cmd, grip_target_3d)

            if task == "compliant_lift_3d":
                oz = float(d.xpos[obj_bid][2])
                ez = float(d.qpos[m.jnt_qposadr[ee_z_id]])
                success = (oz > 0.08) and (abs(oz - (ez + 0.02)) < 0.06)
            else:
                ox = float(d.xpos[obj_bid][0])
                success = ox > 0.06

            if ctrl_mode == "open_loop":
                rec["slipped"] = not success
                rec["any_slip"] = any_slip
                rec["tac_max"] = tac_max
                rec["wrist_max"] = wrist_max
                rec["film_max"] = film_max
            rec[f"{ctrl_mode}_open"] = bool(success)
            rec[f"{ctrl_mode}_rescued"] = bool(success and not crushed)
            rec[f"{ctrl_mode}_crushed"] = bool(crushed)
            rec[f"{ctrl_mode}_boost_fired"] = bool(boost_fired)

        ep_records.append(rec)

    def _summarize_3d_subset(sub: list[dict[str, Any]]) -> dict[str, Any]:
        slips = [r for r in sub if r["slipped"]]
        held = [r for r in sub if not r["slipped"]]
        y_op = [1 if r["slipped"] else 0 for r in sub]
        zs_sub = [r for r in sub if r["slipped"] or (not r["any_slip"])]
        y_zs = [1 if r["slipped"] else 0 for r in zs_sub]
        tac_op = float(roc_auc_score(y_op, [r["tac_max"] for r in sub])) if len(set(y_op)) > 1 else 0.5
        wri_op = float(roc_auc_score(y_op, [r["wrist_max"] for r in sub])) if len(set(y_op)) > 1 else 0.5
        film_op = float(roc_auc_score(y_op, [r["film_max"] for r in sub])) if len(set(y_op)) > 1 else 0.5
        tac_zs = float(roc_auc_score(y_zs, [r["tac_max"] for r in zs_sub])) if len(set(y_zs)) > 1 else 0.5

        ctrl_res = {}
        for cm in ctrl_modes:
            n_s, n_h = len(slips), len(held)
            k_resc = sum(int(r[f"{cm}_rescued"]) for r in slips)
            k_sc = sum(int(r[f"{cm}_crushed"]) for r in slips)
            k_hc = sum(int(r[f"{cm}_crushed"]) for r in held)
            k_hfb = sum(int(r[f"{cm}_boost_fired"]) for r in held)
            # Failure-mode breakdown on slips
            fm_dropped_nocrush = sum(int((not r[f"{cm}_open"]) and (not r[f"{cm}_crushed"])) for r in slips)
            fm_crushed_while_rescuing = sum(int(r[f"{cm}_open"] and r[f"{cm}_crushed"]) for r in slips)
            fm_crushed_and_dropped = sum(int((not r[f"{cm}_open"]) and r[f"{cm}_crushed"]) for r in slips)
            ctrl_res[cm] = {
                "n_slips": n_s,
                "n_held": n_h,
                "uncrushed_rescue_pct": round(100.0 * k_resc / max(1, n_s), 2),
                "uncrushed_rescue_ci95": list(wilson_ci(k_resc, n_s)),
                "slip_crush_pct": round(100.0 * k_sc / max(1, n_s), 2),
                "slip_crush_ci95": list(wilson_ci(k_sc, n_s)),
                "held_crush_pct": round(100.0 * k_hc / max(1, n_h), 2),
                "held_crush_ci95": list(wilson_ci(k_hc, n_h)),
                "held_false_boost_pct": round(100.0 * k_hfb / max(1, n_h), 2),
                "failure_modes_on_slips": {
                    "rescued_uncrushed": k_resc,
                    "dropped_without_crush": fm_dropped_nocrush,
                    "crushed_while_rescuing": fm_crushed_while_rescuing,
                    "crushed_and_dropped": fm_crushed_and_dropped,
                },
            }
        return {
            "n_episodes": len(sub),
            "n_slips": len(slips),
            "n_held": len(held),
            "tac_op_auroc": round(tac_op, 4),
            "tac_zs_auroc": round(tac_zs, 4),
            "wrist_op_auroc": round(wri_op, 4),
            "film_zero_shot_op_auroc": round(film_op, 4),
            "reflex_3d": ctrl_res,
        }

    overall = _summarize_3d_subset(ep_records)
    per_task = {
        tk: _summarize_3d_subset([r for r in ep_records if r["task"] == tk])
        for tk in ("compliant_lift_3d", "friction_pull_3d")
    }
    return {"overall": overall, "per_task": per_task}


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def _summarize_reflex_outcomes(
    outs_s: list[dict[str, Any]], outs_h: list[dict[str, Any]], grippers: tuple[str, ...]
) -> dict[str, Any]:
    n_s, n_h = len(outs_s), len(outs_h)
    k_resc = sum(int(o["rescued"]) for o in outs_s)
    k_open = sum(int(o["opened"]) for o in outs_s)
    k_sc = sum(int(o["crushed"]) for o in outs_s)
    k_hfb = sum(int(o["boost_fired"]) for o in outs_h)
    k_hc = sum(int(o["crushed"]) for o in outs_h)

    per_g = {}
    for g in grippers:
        gs = [o for o in outs_s if o["gripper"] == g]
        gh = [o for o in outs_h if o["gripper"] == g]
        ks = sum(int(o["rescued"]) for o in gs)
        kc = sum(int(o["crushed"]) for o in gs)
        khc = sum(int(o["crushed"]) for o in gh)
        khf = sum(int(o["boost_fired"]) for o in gh)
        per_g[g] = {
            "n_slips": len(gs),
            "n_held": len(gh),
            "uncrushed_rescue_pct": round(100.0 * ks / max(1, len(gs)), 2),
            "uncrushed_rescue_ci95": list(wilson_ci(ks, len(gs))),
            "slip_crush_pct": round(100.0 * kc / max(1, len(gs)), 2),
            "held_false_boost_pct": round(100.0 * khf / max(1, len(gh)), 2),
            "held_crush_pct": round(100.0 * khc / max(1, len(gh)), 2),
        }

    return {
        "n_slips": n_s,
        "n_held": n_h,
        "uncrushed_rescue_pct": round(100.0 * k_resc / max(1, n_s), 2),
        "uncrushed_rescue_ci95": list(wilson_ci(k_resc, n_s)),
        "raw_opened_pct": round(100.0 * k_open / max(1, n_s), 2),
        "slip_crush_pct": round(100.0 * k_sc / max(1, n_s), 2),
        "slip_crush_ci95": list(wilson_ci(k_sc, n_s)),
        "held_false_boost_pct": round(100.0 * k_hfb / max(1, n_h), 2),
        "held_false_boost_ci95": list(wilson_ci(k_hfb, n_h)),
        "held_crush_pct": round(100.0 * k_hc / max(1, n_h), 2),
        "held_crush_ci95": list(wilson_ci(k_hc, n_h)),
        "mean_excess_impulse_Ns": round(float(np.mean([o["excess_impulse"] for o in outs_s + outs_h])), 3),
        "per_gripper": per_g,
    }


def _build_balanced_reflex_suite(
    stribeck_test: list[dict[str, Any]],
    grippers: tuple[str, ...],
    tasks: tuple[str, ...],
    target_slips_per_g: int,
    target_held_per_g: int,
    pool: mp.pool.Pool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build balanced feasible-slip & safe-held closed-loop test suite across ALL 5 grippers."""
    def _is_feas_slip(r: dict[str, Any]) -> bool:
        return r["slipped"] and float(r["need_true"]) * 1.25 < GRIPPERS[r["gripper"]]["fmax"]

    def _is_safe_held(r: dict[str, Any]) -> bool:
        return (not r["slipped"]) and float(r["grip"]) < 0.78 * GRIPPERS[r["gripper"]]["fmax"]

    slips_by_g = {g: [r for r in stribeck_test if r["gripper"] == g and _is_feas_slip(r)] for g in grippers}
    held_by_g = {g: [r for r in stribeck_test if r["gripper"] == g and _is_safe_held(r)] for g in grippers}

    standard_counts = {g: {"std_test_feasible_slips": len(slips_by_g[g]), "std_test_safe_held": len(held_by_g[g])} for g in grippers}

    # Top up any gripper below target using physically randomized holdable (g, t) episodes
    extra_jobs = []
    seed_cursor = 200000
    for g in grippers:
        holdable_tasks = [t for t in tasks if needed_grip(g, t, 0.18) * 1.25 < GRIPPERS[g]["fmax"]]
        if not holdable_tasks:
            holdable_tasks = ["drawer_light"]
        standard_counts[g]["holdable_tasks"] = holdable_tasks

        need_s = max(0, target_slips_per_g - len(slips_by_g[g]))
        need_h = max(0, target_held_per_g - len(held_by_g[g]))
        # Over-sample 2.2x candidates to guarantee enough verified slips/held after open-loop sim
        for i in range(int(math.ceil(need_s * 2.2))):
            t = holdable_tasks[i % len(holdable_tasks)]
            sf = (0.55, 0.70, 0.82)[i % 3]
            ep = sample_episode_params(g, t, sf, 0.70, seed_cursor)
            ep["_purpose"] = "slip"
            extra_jobs.append(ep)
            seed_cursor += 1
        for i in range(int(math.ceil(need_h * 1.6))):
            t = holdable_tasks[i % len(holdable_tasks)]
            sf = (1.30, 1.55)[i % 2]
            ep = sample_episode_params(g, t, sf, 0.70, seed_cursor)
            ep["_purpose"] = "held"
            extra_jobs.append(ep)
            seed_cursor += 1

    if extra_jobs:
        extra_runs = pool.map(_worker_sim_job, extra_jobs, chunksize=8)
        for r in extra_runs:
            g = r["gripper"]
            if r.get("_purpose") == "slip" and _is_feas_slip(r) and len(slips_by_g[g]) < target_slips_per_g:
                slips_by_g[g].append(r)
            elif r.get("_purpose") == "held" and _is_safe_held(r) and len(held_by_g[g]) < target_held_per_g:
                held_by_g[g].append(r)

    reflex_slips = [r for g in grippers for r in slips_by_g[g][:target_slips_per_g]]
    reflex_held = [r for g in grippers for r in held_by_g[g][:target_held_per_g]]
    for g in grippers:
        standard_counts[g]["balanced_suite_slips"] = len(slips_by_g[g][:target_slips_per_g])
        standard_counts[g]["balanced_suite_held"] = len(held_by_g[g][:target_held_per_g])
    return reflex_slips, reflex_held, standard_counts


def run_all(smoke: bool = False) -> None:
    t_start = time.time()
    out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./out_slip_v4")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ctx = mp.get_context("spawn")
    n_workers = min(4, os.cpu_count() or 2)
    print(f"Micro-Slip v4 starting | device={device} | workers={n_workers} | smoke={smoke}", flush=True)

    grippers = ("franka_hand", "digit_gel") if smoke else tuple(GRIPPERS.keys())
    tasks = ("drawer_light", "drawer_softclose", "cabinet_magnet") if smoke else tuple(TASKS.keys())
    sfs = (0.65, 1.25) if smoke else SF_GRID

    # Strict Train / Val / Test split replicates
    # Full: 5 grippers x 7 tasks x 4 SFs x 6 reps = 840 Stribeck (280 train, 140 val, 420 test)
    #       + 5 x 7 x 4 x 2 reps = 280 Coulomb (140 val, 140 test) => 1,120 total Stage-1 episodes
    stribeck_reps = (0, 1, 2) if smoke else (0, 1, 2, 3, 4, 5)
    coulomb_reps = (1, 2) if smoke else (2, 3)

    def _split_name(rep: int, is_smoke: bool) -> str:
        if is_smoke:
            return "train" if rep == 0 else ("val" if rep == 1 else "test")
        return "train" if rep in (0, 1) else ("val" if rep == 2 else "test")

    # ------------------------------------------------------------------
    # [1/5] Physically Randomized Stribeck + Coulomb Dataset Generation
    # ------------------------------------------------------------------
    jobs: list[dict[str, Any]] = []
    ep_seed = 1000
    for sr, reps in ((0.70, stribeck_reps), (1.00, coulomb_reps)):
        for rep in reps:
            sp = _split_name(rep, smoke)
            for g, t, sf in itertools.product(grippers, tasks, sfs):
                ep = sample_episode_params(g, t, sf, sr, ep_seed)
                ep["split"] = sp
                ep["rep"] = rep
                jobs.append(ep)
                ep_seed += 1

    print(f"[1/5] Simulating {len(jobs)} physically randomized episodes across {n_workers} workers...", flush=True)
    with ctx.Pool(n_workers) as pool:
        all_runs = pool.map(_worker_sim_job, jobs, chunksize=8)
    print(f"[1/5] Dataset complete in {round(time.time() - t_start, 1)}s", flush=True)

    stribeck_runs = [r for r in all_runs if r["stribeck_base"] < 0.99]
    coulomb_runs = [r for r in all_runs if r["stribeck_base"] >= 0.99]
    s_train = [r for r in stribeck_runs if r["split"] == "train"]
    s_val = [r for r in stribeck_runs if r["split"] == "val"]
    s_test = [r for r in stribeck_runs if r["split"] == "test"]
    c_val = [r for r in coulomb_runs if r["split"] == "val"]
    c_test = [r for r in coulomb_runs if r["split"] == "test"]
    print(
        f"  Stribeck splits: train={len(s_train)} (slips={sum(r['slipped'] for r in s_train)}), "
        f"val={len(s_val)} (slips={sum(r['slipped'] for r in s_val)}), "
        f"test={len(s_test)} (slips={sum(r['slipped'] for r in s_test)})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # [2/5] 5-Fold LOGO-CV Causal Dilated TCNs & Gripper-Disjoint Calibration
    # ------------------------------------------------------------------
    epochs_tcn = 3 if smoke else 12
    print("[2/5] Training 5-Fold LOGO-CV Causal Dilated TCNs (15-D non-collinear features)...", flush=True)
    fold_films: dict[str, FiLMTacWristTCN] = {}
    fold_concats: dict[str, TemporalSlipTCN] = {}

    for hold_g in grippers:
        tr_runs = [r for r in s_train if r["gripper"] != hold_g]
        eval_g_runs = [r for r in all_runs if r["gripper"] == hold_g and r["split"] in ("val", "test")]
        X_tr, y_tr = _build_windows_from_runs(tr_runs, stride=3)
        m_w = _train_model(TemporalSlipTCN(len(WRI_CH), 64), X_tr, y_tr, WRI_CH, device, seed=42, epochs=epochs_tcn)
        m_t = _train_model(TemporalSlipTCN(len(TAC_CH), 64), X_tr, y_tr, TAC_CH, device, seed=42, epochs=epochs_tcn)
        m_c = _train_model(TemporalSlipTCN(len(FUSE_CH), 64), X_tr, y_tr, FUSE_CH, device, seed=42, epochs=epochs_tcn)
        m_f = _train_model(FiLMTacWristTCN(TAC_CH, WRI_CH, 48), X_tr, y_tr, None, device, seed=42, epochs=epochs_tcn)
        fold_films[hold_g] = m_f
        fold_concats[hold_g] = m_c
        _score_runs(m_w, eval_g_runs, WRI_CH, "scores_wrist_tcn", device)
        _score_runs(m_t, eval_g_runs, TAC_CH, "scores_tac_tcn", device)
        _score_runs(m_c, eval_g_runs, FUSE_CH, "scores_concat_tcn", device)
        _score_runs(m_f, eval_g_runs, None, "scores_film_tcn", device)

    det_specs = [
        ("wrist_drop_legacy", "scores_wdrop"),
        ("wrist_hp_jerk", "scores_whp"),
        ("wrist_ema_vib", "scores_ema_vib"),
        ("wrist_grip_ratio", "scores_ratio"),
        ("tactile_shear_lag", "scores_tac"),
        ("wrist_tcn", "scores_wrist_tcn"),
        ("tac_tcn", "scores_tac_tcn"),
        ("tacwrist_concat_tcn", "scores_concat_tcn"),
        ("tacwrist_film_fuse", "scores_film_tcn"),
    ]

    cal_table = []
    thrs_disjoint: dict[tuple[str, float], dict[str, float]] = {}
    for fpr in (0.01, 0.05, 0.10):
        for dname, skey in det_specs:
            t_fold = calibrate_gripper_disjoint(s_val, skey, grippers, fpr)
            thrs_disjoint[(dname, fpr)] = t_fold
            m = eval_detector_gripper_disjoint(s_test, skey, t_fold)
            cal_table.append({"detector": dname, "target_fpr": fpr, **m})
            if fpr == 0.05:
                r50 = m["recall_at_lead_ms"]["ge_50ms"]["pct"]
                print(
                    f"  [DisjointCal@5%] {dname:20s} caught={m['caught_pct']:5.1f}% "
                    f"warn={m['warning_median_ms']:5.1f}ms R@50ms={r50:5.1f}% "
                    f"fpr_held={m['fpr_all_held_pct']:5.1f}% auroc={m['auroc_preloss']:.3f}",
                    flush=True,
                )

    # Paired warning-time analysis at 5% target FPR (Priority #2)
    paired_analysis = {
        "film_vs_concat_5pct": paired_warning_comparison(
            s_test,
            "scores_film_tcn", thrs_disjoint[("tacwrist_film_fuse", 0.05)],
            "scores_concat_tcn", thrs_disjoint[("tacwrist_concat_tcn", 0.05)],
        ),
        "film_vs_tac_tcn_5pct": paired_warning_comparison(
            s_test,
            "scores_film_tcn", thrs_disjoint[("tacwrist_film_fuse", 0.05)],
            "scores_tac_tcn", thrs_disjoint[("tac_tcn", 0.05)],
        ),
        "film_vs_wrist_tcn_5pct": paired_warning_comparison(
            s_test,
            "scores_film_tcn", thrs_disjoint[("tacwrist_film_fuse", 0.05)],
            "scores_wrist_tcn", thrs_disjoint[("wrist_tcn", 0.05)],
        ),
        "film_vs_tactile_shear_lag_5pct": paired_warning_comparison(
            s_test,
            "scores_film_tcn", thrs_disjoint[("tacwrist_film_fuse", 0.05)],
            "scores_tac", thrs_disjoint[("tactile_shear_lag", 0.05)],
        ),
    }
    print(f"  [Paired Warning FiLM vs Concat @5%] {paired_analysis['film_vs_concat_5pct']}", flush=True)

    # Physics comparison: Coulomb vs Stribeck (strictly gripper-disjoint calibration on each regime's val)
    physics_comp = []
    for regime_name, sr_val, r_val, r_test in (("coulomb", 1.0, c_val, c_test), ("stribeck", 0.70, s_val, s_test)):
        for dname, skey in (
            ("wrist_ema_vib", "scores_ema_vib"),
            ("wrist_grip_ratio", "scores_ratio"),
            ("tactile_shear_lag", "scores_tac"),
            ("wrist_tcn", "scores_wrist_tcn"),
            ("tac_tcn", "scores_tac_tcn"),
            ("tacwrist_concat_tcn", "scores_concat_tcn"),
            ("tacwrist_film_fuse", "scores_film_tcn"),
        ):
            t_fold = calibrate_gripper_disjoint(r_val, skey, grippers, 0.05)
            m = eval_detector_gripper_disjoint(r_test, skey, t_fold)
            physics_comp.append({"regime": regime_name, "stribeck_base": sr_val, "detector": dname, **m})

    # ------------------------------------------------------------------
    # [3/5] 3-Seed Independent PPO (Val Checkpoint Selection) & Balanced 5-Gripper Closed-Loop Rescue
    # ------------------------------------------------------------------
    ppo_seeds = (101,) if smoke else (101, 202, 303)
    n_ppo_it = 2 if smoke else 8
    target_slips_g = 3 if smoke else 64   # 5 x 64 = 320 balanced feasible slips!
    target_held_g = 3 if smoke else 36    # 5 x 36 = 180 balanced safe held!

    print(f"[3/5] Training {len(ppo_seeds)}-seed LOGO-CV Cost-Aware PPO (Val checkpoint selection) & running balanced 5-gripper rescue...", flush=True)
    fold_ppo_by_seed: dict[int, dict[str, ProportionalRLPolicy]] = {ps: {} for ps in ppo_seeds}
    ppo_val_utils: dict[int, dict[str, float]] = {ps: {} for ps in ppo_seeds}

    with ctx.Pool(n_workers) as pool:
        for hold_g in grippers:
            tr_g = [r for r in s_train if r["gripper"] != hold_g]
            va_g = [r for r in s_val if r["gripper"] != hold_g]
            for ps in ppo_seeds:
                pol, val_u = _train_ppo_policy_parallel(
                    tr_g, va_g, fold_films[hold_g], device, pool,
                    n_iters=n_ppo_it, seed=ps + grippers.index(hold_g) * 17, smoke=smoke,
                )
                fold_ppo_by_seed[ps][hold_g] = pol
                ppo_val_utils[ps][hold_g] = val_u
            print(f"  [PPO fold={hold_g}] val_utils={ {ps: ppo_val_utils[ps][hold_g] for ps in ppo_seeds} }", flush=True)

        # Build balanced 5-gripper closed-loop reflex test suite
        reflex_slips, reflex_held, suite_stats = _build_balanced_reflex_suite(
            s_test, grippers, tasks, target_slips_g, target_held_g, pool,
        )
        # Score any newly topped-up episodes with fold FiLM & Concat models so Bang-Bang thresholds apply
        new_eps = [r for r in reflex_slips + reflex_held if "scores_film_tcn" not in r]
        if new_eps:
            for g in grippers:
                g_new = [r for r in new_eps if r["gripper"] == g]
                if g_new:
                    _score_runs(fold_films[g], g_new, None, "scores_film_tcn", device)
                    _score_runs(fold_concats[g], g_new, FUSE_CH, "scores_concat_tcn", device)
        print(f"  Balanced Reflex Suite: {len(reflex_slips)} feasible slips + {len(reflex_held)} safe held | {suite_stats}", flush=True)

        film_sds = {g: _cpu_state_dict(fold_films[g]) for g in grippers}
        concat_sds = {g: _cpu_state_dict(fold_concats[g]) for g in grippers}

        def _first_trig(r: dict[str, Any], skey: str, thr_map: dict[str, float]) -> float | None:
            hit = np.where(r[skey] > thr_map[r["gripper"]])[0]
            return float(r["times"][int(hit[0])]) if len(hit) > 0 else None

        reflex_eval = []

        # Evaluate Open-Loop, Bang-Bang (Tactile & FiLM), Continuous p_slip (Concat & FiLM)
        single_specs = [
            ("open_loop_nominal", "open_loop", None, None, None),
            ("bang_bang_tactile", "bang_bang", "scores_tac", thrs_disjoint[("tactile_shear_lag", 0.05)], None),
            ("bang_bang_film", "bang_bang", "scores_film_tcn", thrs_disjoint[("tacwrist_film_fuse", 0.05)], None),
            ("p_slip_concat", "p_slip_concat", None, None, concat_sds),
            ("p_slip_film", "p_slip_film", None, None, film_sds),
        ]
        for name, mode, skey, tmap, sd_map in single_specs:
            s_jobs = [
                dict(
                    ep=_strip_ep_for_worker(r), mode=mode,
                    trig_t=_first_trig(r, skey, tmap) if skey and tmap else None,
                    state_dict=sd_map[r["gripper"]] if sd_map else None,
                )
                for r in reflex_slips
            ]
            h_jobs = [
                dict(
                    ep=_strip_ep_for_worker(r), mode=mode,
                    trig_t=_first_trig(r, skey, tmap) if skey and tmap else None,
                    state_dict=sd_map[r["gripper"]] if sd_map else None,
                )
                for r in reflex_held
            ]
            outs_s = pool.map(_reflex_worker_eval, s_jobs, chunksize=4)
            outs_h = pool.map(_reflex_worker_eval, h_jobs, chunksize=4)
            row = {"method": name, **_summarize_reflex_outcomes(outs_s, outs_h, grippers)}
            reflex_eval.append(row)
            print(
                f"  [Reflex] {name:22s} rescue={row['uncrushed_rescue_pct']:5.1f}% "
                f"(CI {row['uncrushed_rescue_ci95']}) crush_s={row['slip_crush_pct']:5.1f}% "
                f"held_fb={row['held_false_boost_pct']:5.1f}% held_crush={row['held_crush_pct']:5.1f}%",
                flush=True,
            )

        # Evaluate 3 independent PPO seeds + aggregate across seeds
        ppo_seed_rows = []
        all_ppo_outs_s, all_ppo_outs_h = [], []
        for ps in ppo_seeds:
            ppo_sds = {g: _cpu_state_dict(fold_ppo_by_seed[ps][g]) for g in grippers}
            s_jobs = [dict(ep=_strip_ep_for_worker(r), mode="ppo", state_dict=ppo_sds[r["gripper"]]) for r in reflex_slips]
            h_jobs = [dict(ep=_strip_ep_for_worker(r), mode="ppo", state_dict=ppo_sds[r["gripper"]]) for r in reflex_held]
            outs_s = pool.map(_reflex_worker_eval, s_jobs, chunksize=4)
            outs_h = pool.map(_reflex_worker_eval, h_jobs, chunksize=4)
            all_ppo_outs_s.extend(outs_s)
            all_ppo_outs_h.extend(outs_h)
            srow = {"method": f"ppo_cost_aware_seed{ps}", "seed": ps, **_summarize_reflex_outcomes(outs_s, outs_h, grippers)}
            ppo_seed_rows.append(srow)
            print(
                f"  [Reflex] {srow['method']:22s} rescue={srow['uncrushed_rescue_pct']:5.1f}% "
                f"crush_s={srow['slip_crush_pct']:5.1f}% held_fb={srow['held_false_boost_pct']:5.1f}% "
                f"held_crush={srow['held_crush_pct']:5.1f}%",
                flush=True,
            )

        ppo_agg = {
            "method": "ppo_cost_aware_3seed_mean",
            "seeds": list(ppo_seeds),
            "per_seed": ppo_seed_rows,
            "uncrushed_rescue_pct_mean": round(float(np.mean([r["uncrushed_rescue_pct"] for r in ppo_seed_rows])), 2),
            "uncrushed_rescue_pct_std": round(float(np.std([r["uncrushed_rescue_pct"] for r in ppo_seed_rows])), 2),
            "slip_crush_pct_mean": round(float(np.mean([r["slip_crush_pct"] for r in ppo_seed_rows])), 2),
            "slip_crush_pct_std": round(float(np.std([r["slip_crush_pct"] for r in ppo_seed_rows])), 2),
            "held_false_boost_pct_mean": round(float(np.mean([r["held_false_boost_pct"] for r in ppo_seed_rows])), 2),
            "held_false_boost_pct_std": round(float(np.std([r["held_false_boost_pct"] for r in ppo_seed_rows])), 2),
            "held_crush_pct_mean": round(float(np.mean([r["held_crush_pct"] for r in ppo_seed_rows])), 2),
            "held_crush_pct_std": round(float(np.std([r["held_crush_pct"] for r in ppo_seed_rows])), 2),
            "pooled_across_seeds": _summarize_reflex_outcomes(all_ppo_outs_s, all_ppo_outs_h, grippers),
        }
        reflex_eval.append(ppo_agg)

        # ------------------------------------------------------------------
        # [4/5] Hardware Sensitivity (R, k) for Tactile, FiLM, and PPO
        # ------------------------------------------------------------------
        print("[4/5] Running Hardware Sensitivity (R, k)...", flush=True)
        configs = [(1.0, 1.0)] if smoke else [(0.5, 1.0), (1.0, 1.0), (2.0, 1.0), (1.0, 0.5), (1.0, 2.0)]
        sens_grippers = grippers if smoke else ("franka_hand", "finray_tpu", "digit_gel")
        sens_tasks = ("drawer_softclose", "cabinet_magnet") if smoke else ("drawer_softclose", "cabinet_magnet", "wet_handle")
        sens_jobs = []
        s_seed = 500000
        for ds_f, ks_f in configs:
            for rep_sp in ("val", "test"):
                for g in sens_grippers:
                    for t in sens_tasks:
                        for sf in (0.65, 0.90, 1.25, 1.85):
                            ep = sample_episode_params(g, t, sf, 0.70, s_seed, dome_scale=ds_f, k_scale_override=ks_f)
                            ep["split"] = rep_sp
                            sens_jobs.append(ep)
                            s_seed += 1
        sens_runs = pool.map(_worker_sim_job, sens_jobs, chunksize=4)
        for g in sens_grippers:
            g_runs = [r for r in sens_runs if r["gripper"] == g]
            _score_runs(fold_films[g], g_runs, None, "scores_film_tcn", device)

        ppo_s0_sds = {g: _cpu_state_dict(fold_ppo_by_seed[ppo_seeds[0]][g]) for g in grippers}
        block_sz = len(sens_grippers) * len(sens_tasks) * 4 * 2
        sens_summary = []
        for ci, (ds_f, ks_f) in enumerate(configs):
            block = sens_runs[ci * block_sz : (ci + 1) * block_sz]
            b_val = [r for r in block if r["split"] == "val"]
            b_test = [r for r in block if r["split"] == "test"]
            thr_t = calibrate_gripper_disjoint(b_val, "scores_tac", sens_grippers, 0.05)
            thr_f = calibrate_gripper_disjoint(b_val, "scores_film_tcn", sens_grippers, 0.05)
            s_slips = [r for r in b_test if r["slipped"] and float(r["need_true"]) * 1.25 < GRIPPERS[r["gripper"]]["fmax"]][:12]
            p_jobs = [dict(ep=_strip_ep_for_worker(r), mode="ppo", state_dict=ppo_s0_sds[r["gripper"]]) for r in s_slips]
            p_outs = pool.map(_reflex_worker_eval, p_jobs, chunksize=4) if p_jobs else []
            sens_summary.append({
                "dome_scale": ds_f,
                "k_scale": ks_f,
                "tac": eval_detector_gripper_disjoint(b_test, "scores_tac", thr_t),
                "film_fuse": eval_detector_gripper_disjoint(b_test, "scores_film_tcn", thr_f),
                "ppo_uncrushed_rescue_pct": round(100.0 * sum(int(o["rescued"]) for o in p_outs) / max(1, len(p_outs)), 2),
                "ppo_n_slips": len(p_outs),
            })

    # ------------------------------------------------------------------
    # [5/5] Zero-Shot 1-DoF -> 3D 4-DoF Multi-Axis MuJoCo PPO Transfer
    # ------------------------------------------------------------------
    print("[5/5] Running Zero-Shot 1-DoF -> 3D 4-DoF PPO Transfer Validation...", flush=True)
    ppo_ens = [fold_ppo_by_seed[ppo_seeds[0]][g] for g in grippers]
    film_ens = [fold_films[g] for g in grippers]
    val_3d = run_3d_validation(ppo_ens, film_ens, device, smoke=smoke)
    print(f"  [3D Validation Overall] {val_3d['overall']}", flush=True)

    final_out = {
        "version": "v4",
        "total_elapsed_s": round(time.time() - t_start, 1),
        "feature_names": FEATURE_NAMES,
        "tac_channels": TAC_CH,
        "wri_channels": WRI_CH,
        "dataset_summary": {
            "total_stage1_runs": len(all_runs),
            "stribeck_train": len(s_train),
            "stribeck_val": len(s_val),
            "stribeck_test": len(s_test),
            "coulomb_val": len(c_val),
            "coulomb_test": len(c_test),
        },
        "calibrated_roc_table": cal_table,
        "paired_warning_analysis": paired_analysis,
        "coulomb_vs_stribeck": physics_comp,
        "balanced_reflex_suite_stats": suite_stats,
        "ppo_val_utilities": {str(k): v for k, v in ppo_val_utils.items()},
        "cost_aware_reflex": reflex_eval,
        "parameter_sensitivity": sens_summary,
        "validation_3d": val_3d,
    }
    out_path = out_dir / "slip_v4_results.json"
    out_path.write_text(json.dumps(final_out, indent=2))
    print(f"SAVED {out_path} in {final_out['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    run_all(smoke=("--smoke" in sys.argv))
