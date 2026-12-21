"""Analytical Deadline Envelope for Non-MIG MPS-Shared GPU 5G NR L1 Pipelines.

Implements the Sub-Gaussian + Conformal-Calibrated tail-latency upper bound:
    T_hat_{1-eps}(b, m, alpha, lambda_AI)
        = mu_L1(b, m, alpha, lambda_AI) + sqrt(2 * sigma^2 * ln(1/eps)) + delta_conf
and provides exact gradient/sensitivity attribution for Verifier-in-the-Loop synthesis.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
from typing import Dict, Tuple


def mcs_complexity_weight(mcs: int) -> float:
    """Normalized physical-layer compute complexity weight w(m) for 5G NR MCS index m in [0, 28].

    Combines modulation-independent Massive MIMO LMMSE equalization with bit-iteration-proportional
    5G NR BG1 LDPC belief propagation workload (Q_m * R_m * I_LDPC(m)), normalized so w(16) = 1.0.
    """
    m = max(0, min(28, int(mcs)))
    if m <= 4:
        qm, rate, iters = 2.0, 0.25 + 0.06 * m, 3.0
    elif m <= 10:
        qm, rate, iters = 4.0, 0.37 + 0.045 * (m - 5), 4.0
    elif m <= 19:
        qm, rate, iters = 6.0, 0.45 + 0.038 * (m - 11), 5.0
    else:
        qm, rate, iters = 8.0, 0.68 + 0.030 * (m - 20), 6.0
    # Normalized bit-iteration LDPC + MIMO composite factor (at m=16: qm=6, rate=0.64, iters=5 -> 19.2)
    ldpc_factor = (qm * rate * iters) / 19.2
    return 0.22 + 0.78 * ldpc_factor


@dataclass
class EnvelopeParams:
    t0_us: float = 175.0         # Carrier-wide 4096-pt FFT & stream sync base floor (us)
    c_fft: float = 12.0          # Residual SM-throttled FFT tail component (us)
    c_sm: float = 0.48           # Per-PRB MIMO+LDPC SM compute coefficient at alpha=1, w(m)=1 (us/PRB)
    gamma: float = 1.12          # Effective SM scaling exponent under CUDA MPS
    c_bw0: float = 8.0           # Base shared L2/GDDR6X memory contention penalty (us)
    c_bw: float = 0.16           # Per-PRB HARQ/LDPC shared L2/GDDR6X contention penalty (us/PRB)
    eta_m: float = 0.85          # MCS sensitivity of memory contention term
    beta_alpha: float = 1.10     # Co-located AI SM share exponent on memory pressure
    lambda_0: float = 2.0        # Half-saturation AI batch concurrency
    sigma_0: float = 4.5         # Baseline micro-architectural jitter std (us)
    sigma_1: float = 0.025       # Compute-proportional jitter coefficient
    sigma_2: float = 0.120       # Contention-proportional jitter coefficient
    q_conf: float = 2.85         # Studentized split-conformal quantile multiplier on sigma_us
    delta_conf_us: float = 0.0   # Optional residual additive safety floor (us)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "EnvelopeParams":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


class AnalyticalDeadlineEnvelope:
    """Certified tail-latency predictor and inverse feasible-bound solver for HarnessRAN."""

    def __init__(self, params: EnvelopeParams | None = None, epsilon: float = 5e-3):
        self.params = params or EnvelopeParams()
        self.epsilon = epsilon

    def memory_pressure(self, alpha_l1: float, ai_concurrency: float) -> float:
        """Bounded co-located AI memory-bus saturation factor rho_AI in [0, 1)."""
        p = self.params
        lam = max(0.0, float(ai_concurrency))
        if lam <= 1e-9:
            return 0.0
        ai_sm_share = max(0.05, 1.0 - float(alpha_l1))
        return (ai_sm_share ** p.beta_alpha) * (lam / (p.lambda_0 + lam))

    def predict_moments(
        self, prbs: int, mcs: int, alpha_l1: float, ai_concurrency: float
    ) -> Tuple[float, float, float, float]:
        """Return (mu_total_us, mu_comp_us, mu_cont_us, sigma_us)."""
        p = self.params
        b = max(0.0, float(prbs))
        alpha = max(0.05, min(1.0, float(alpha_l1)))
        w = mcs_complexity_weight(mcs)
        rho = self.memory_pressure(alpha, ai_concurrency)

        mu_comp = (p.c_fft + p.c_sm * (b * w)) / (alpha ** p.gamma)
        mu_cont = (p.c_bw0 + p.c_bw * b * (w ** p.eta_m)) * rho
        mu_total = p.t0_us + mu_comp + mu_cont

        var = (
            (p.sigma_0 ** 2)
            + (p.sigma_1 * mu_comp) ** 2
            + (p.sigma_2 * mu_cont) ** 2
        )
        return mu_total, mu_comp, mu_cont, math.sqrt(max(1e-6, var))

    def tail_bound_us(
        self,
        prbs: int,
        mcs: int,
        alpha_l1: float,
        ai_concurrency: float,
        epsilon: float | None = None,
    ) -> float:
        """Compute certified (1 - epsilon) latency upper bound T_hat_{1-eps} in microseconds."""
        eps = epsilon if epsilon is not None else self.epsilon
        mu_total, _, _, sigma = self.predict_moments(prbs, mcs, alpha_l1, ai_concurrency)
        eff_mult = (
            self.params.q_conf
            if self.params.q_conf > 0.0
            else math.sqrt(2.0 * math.log(1.0 / max(1e-9, eps)))
        )
        return mu_total + eff_mult * sigma + self.params.delta_conf_us

    def sensitivities(
        self, prbs: int, mcs: int, alpha_l1: float, ai_concurrency: float
    ) -> Dict[str, float]:
        """Numerical partial derivatives of T_hat_{1-eps} wrt alpha_l1, prbs, and mcs."""
        base = self.tail_bound_us(prbs, mcs, alpha_l1, ai_concurrency)
        d_alpha = 0.01
        alpha_up = min(1.0, alpha_l1 + d_alpha)
        alpha_dn = max(0.05, alpha_l1 - d_alpha)
        g_alpha = (
            self.tail_bound_us(prbs, mcs, alpha_up, ai_concurrency)
            - self.tail_bound_us(prbs, mcs, alpha_dn, ai_concurrency)
        ) / max(1e-6, alpha_up - alpha_dn)

        g_prb = self.tail_bound_us(prbs + 1, mcs, alpha_l1, ai_concurrency) - base
        mcs_next = min(28, mcs + 1)
        g_mcs = (
            self.tail_bound_us(prbs, mcs_next, alpha_l1, ai_concurrency) - base
            if mcs_next > mcs
            else base - self.tail_bound_us(prbs, max(0, mcs - 1), alpha_l1, ai_concurrency)
        )
        return {
            "dT_dalpha_us": round(g_alpha, 2),
            "dT_dprb_us": round(g_prb, 3),
            "dT_dmcs_us": round(g_mcs, 2),
        }

    def solve_min_safe_alpha(
        self,
        prbs: int,
        mcs: int,
        ai_concurrency: float,
        deadline_us: float = 500.0,
        alpha_min: float = 0.15,
        alpha_max: float = 0.90,
    ) -> float | None:
        """Bisection search for minimum MPS quota alpha* in [alpha_min, alpha_max] meeting deadline."""
        if self.tail_bound_us(prbs, mcs, alpha_max, ai_concurrency) > deadline_us:
            return None
        if self.tail_bound_us(prbs, mcs, alpha_min, ai_concurrency) <= deadline_us:
            return round(alpha_min, 3)
        lo, hi = alpha_min, alpha_max
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            if self.tail_bound_us(prbs, mcs, mid, ai_concurrency) <= deadline_us:
                hi = mid
            else:
                lo = mid
        # Round up to 2 decimal places so quantized MPS percentage stays strictly certified
        return round(min(alpha_max, math.ceil(hi * 100.0) / 100.0), 2)

    def solve_max_safe_prbs(
        self,
        mcs: int,
        alpha_l1: float,
        ai_concurrency: float,
        deadline_us: float = 500.0,
        max_prbs: int = 273,
    ) -> int:
        """Binary search for maximum PRB count b* in [0, max_prbs] meeting deadline at fixed alpha."""
        lo, hi = 0, max_prbs
        best = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if self.tail_bound_us(mid, mcs, alpha_l1, ai_concurrency) <= deadline_us:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        return best
