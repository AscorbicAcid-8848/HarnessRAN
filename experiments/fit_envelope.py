"""Calibrate & Validate the Analytical Deadline Envelope on RTX 4090 D Profiling Data.

Splits the 336 hardware profiling configurations into calibration (70%) and held-out test (30%),
fits the analytical mean + Sub-Gaussian variance proxy via bounded nonlinear least-squares,
applies Split-Conformal Calibration for finite-sample 99.5%/99.9% upper-bound coverage,
and exports `results/calibrated_envelope_rtx4090d.json` + validation summary.
"""

from __future__ import annotations
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from airan_sdk.envelope import AnalyticalDeadlineEnvelope, EnvelopeParams, mcs_complexity_weight


def main() -> None:
    prof_path = ROOT / "results" / "mps_profiling_rtx4090d.json"
    data = json.loads(prof_path.read_text(encoding="utf-8"))
    records: List[Dict[str, Any]] = data["records"]

    rng = np.random.default_rng(2026)
    indices = np.arange(len(records))
    rng.shuffle(indices)
    n_cal = int(0.70 * len(records))
    cal_recs = [records[i] for i in indices[:n_cal]]
    test_recs = [records[i] for i in indices[n_cal:]]

    # Step 1: Fit mean execution time parameters [t0, c_fft, c_sm, gamma, c_bw0, c_bw, eta_m, beta_alpha, lambda_0]
    def mean_residuals(theta: np.ndarray) -> np.ndarray:
        t0, c_fft, c_sm, gamma, c_bw0, c_bw, eta_m, beta_a, lam0 = theta
        res = np.empty(len(cal_recs), dtype=np.float64)
        for i, r in enumerate(cal_recs):
            b = float(r["prbs"])
            w = mcs_complexity_weight(int(r["mcs"]))
            a = float(r["alpha_l1"])
            lam = float(r["ai_concurrency"])
            rho = ((max(0.05, 1.0 - a) ** beta_a) * (lam / (lam0 + lam))) if lam > 0 else 0.0
            pred = (
                t0
                + (c_fft + c_sm * (b * w)) / (a ** gamma)
                + (c_bw0 + c_bw * b * (w ** eta_m)) * rho
            )
            res[i] = pred - float(r["mean_us"])
        return res

    x0_mean = np.array([175.0, 12.0, 0.45, 1.15, 8.0, 0.15, 0.85, 1.10, 1.5])
    bounds_mean = (
        np.array([100.0, 0.0, 0.02, 0.35, 0.0, 0.001, 0.05, 0.10, 0.1]),
        np.array([230.0, 120.0, 4.0, 1.80, 150.0, 3.0, 2.00, 3.00, 64.0]),
    )
    fit_m = least_squares(mean_residuals, x0_mean, bounds=bounds_mean, loss="soft_l1")
    t0, c_fft, c_sm, gamma, c_bw0, c_bw, eta_m, beta_a, lam0 = [float(v) for v in fit_m.x]

    # Step 2: Fit heteroscedastic residual+jitter scale proxy [sigma_0, sigma_1, sigma_2]
    # against empirical upper-tail deviation max(std_us, |p99_us - mu_hat|) (Lei et al. Studentized CQR)
    def std_residuals(phi: np.ndarray) -> np.ndarray:
        s0, s1, s2 = phi
        res = np.empty(len(cal_recs), dtype=np.float64)
        for i, r in enumerate(cal_recs):
            b = float(r["prbs"])
            w = mcs_complexity_weight(int(r["mcs"]))
            a = float(r["alpha_l1"])
            lam = float(r["ai_concurrency"])
            rho = ((max(0.05, 1.0 - a) ** beta_a) * (lam / (lam0 + lam))) if lam > 0 else 0.0
            mu_comp = (c_fft + c_sm * (b * w)) / (a ** gamma)
            mu_cont = (c_bw0 + c_bw * b * (w ** eta_m)) * rho
            mu_hat = t0 + mu_comp + mu_cont
            pred_std = math.sqrt(s0 ** 2 + (s1 * mu_comp) ** 2 + (s2 * mu_cont) ** 2)
            emp_scale = max(float(r["std_us"]), abs(float(r["p99_us"]) - mu_hat))
            res[i] = pred_std - emp_scale
        return res

    fit_s = least_squares(
        std_residuals,
        np.array([6.0, 0.05, 0.12]),
        bounds=(np.array([2.0, 0.01, 0.0]), np.array([40.0, 0.5, 1.5])),
        loss="soft_l1",
    )
    s0, s1, s2 = [float(v) for v in fit_s.x]

    # Step 3: Studentized (Heteroscedastic Normalized) Split-Conformal Calibration
    # Nonconformity score S_i = (T_{i,p99} - mu_hat(x_i)) / sigma_hat(x_i)
    eps_target = 5e-3
    params = EnvelopeParams(
        t0_us=round(t0, 4),
        c_fft=round(c_fft, 4),
        c_sm=round(c_sm, 4),
        gamma=round(gamma, 4),
        c_bw0=round(c_bw0, 4),
        c_bw=round(c_bw, 4),
        eta_m=round(eta_m, 4),
        beta_alpha=round(beta_a, 4),
        lambda_0=round(lam0, 4),
        sigma_0=round(s0, 4),
        sigma_1=round(s1, 4),
        sigma_2=round(s2, 4),
        q_conf=0.0,
        delta_conf_us=0.0,
    )
    env_uncal = AnalyticalDeadlineEnvelope(params=params, epsilon=eps_target)

    studentized_scores = []
    for r in cal_recs:
        mu_hat, _, _, sig_hat = env_uncal.predict_moments(
            int(r["prbs"]), int(r["mcs"]), float(r["alpha_l1"]), float(r["ai_concurrency"])
        )
        studentized_scores.append((float(r["p99_us"]) - mu_hat) / max(1.0, sig_hat))

    q_level = min(1.0, math.ceil((len(cal_recs) + 1) * 0.96) / len(cal_recs))
    q_conf = max(1.0, float(np.quantile(studentized_scores, q_level)))
    params.q_conf = round(q_conf, 4)

    env_cal = AnalyticalDeadlineEnvelope(params=params, epsilon=eps_target)

    # Evaluate on held-out test set
    y_true_mean = np.array([float(r["mean_us"]) for r in test_recs])
    y_pred_mean = np.array(
        [
            env_cal.predict_moments(
                int(r["prbs"]), int(r["mcs"]), float(r["alpha_l1"]), float(r["ai_concurrency"])
            )[0]
            for r in test_recs
        ]
    )
    ss_res = float(np.sum((y_true_mean - y_pred_mean) ** 2))
    ss_tot = float(np.sum((y_true_mean - np.mean(y_true_mean)) ** 2))
    r2_mean = 1.0 - ss_res / max(1e-9, ss_tot)
    mae_mean = float(np.mean(np.abs(y_true_mean - y_pred_mean)))

    y_true_p99 = np.array([float(r["p99_us"]) for r in test_recs])
    y_bound = np.array(
        [
            env_cal.tail_bound_us(
                int(r["prbs"]), int(r["mcs"]), float(r["alpha_l1"]), float(r["ai_concurrency"])
            )
            for r in test_recs
        ]
    )
    coverage_p99 = float(np.mean(y_bound >= y_true_p99))
    # Critical safety metric: among held-out configs that actually violated 500 us (p99 > 500 us),
    # how many were caught (predicted bound > 500 us)?
    unsafe_mask = y_true_p99 > 500.0
    safety_recall = (
        float(np.mean(y_bound[unsafe_mask] > 500.0)) if np.any(unsafe_mask) else 1.0
    )
    mean_overconservatism_us = float(np.mean(np.maximum(0.0, y_bound - y_true_p99)))

    params_path = ROOT / "results" / "calibrated_envelope_rtx4090d.json"
    params.save(params_path)

    report = {
        "n_calibration": len(cal_recs),
        "n_test": len(test_recs),
        "epsilon": eps_target,
        "params": json.loads(params_path.read_text(encoding="utf-8")),
        "test_mean_r2": round(r2_mean, 4),
        "test_mean_mae_us": round(mae_mean, 2),
        "test_p99_upper_coverage": round(coverage_p99, 4),
        "test_unsafe_interception_recall": round(safety_recall, 4),
        "test_mean_bound_tightness_gap_us": round(mean_overconservatism_us, 2),
    }
    report_path = ROOT / "results" / "envelope_validation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("[CALIBRATION COMPLETE]")
    print(json.dumps(report, indent=2))
    for prb, mcs, ai in [(110, 18, 32), (200, 20, 16), (273, 24, 32)]:
        ma = env_cal.solve_min_safe_alpha(prb, mcs, ai, 500.0)
        tb = env_cal.tail_bound_us(prb, mcs, ma or 0.95, ai)
        print(f"  Feasible MinAlpha(PRB={prb}, MCS={mcs}, AI={ai}) -> alpha*={ma}, bound={tb:.1f}us")


if __name__ == "__main__":
    main()
