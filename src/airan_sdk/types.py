"""Core typed schemas for airan-sdk telemetry, actions, and Harness verification reports."""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class SliceMetrics:
    name: str
    active_ues: int
    demand_mbps: float
    sla_mbps: float
    mean_snr_db: float
    suggested_mcs: int
    priority_weight: float


@dataclass
class GPUState:
    gpu_name: str
    total_sms: int
    mig_supported: bool
    alpha_l1: float          # Fraction of GPU SMs allocated to 5G L1 via CUDA MPS in [0.10, 1.00]
    alpha_ai: float          # Fraction of GPU SMs allocated to co-located Edge AI
    ai_concurrency: int      # Active concurrent LLM requests / batch size (lambda_AI)
    ai_tps: float            # Measured co-located Edge LLM throughput (Tokens/s)
    l1_mean_us: float        # Recent 5G L1 slot mean latency (microseconds)
    l1_p99_us: float         # Recent 5G L1 slot p99 latency (microseconds)
    violation_rate: float    # Fraction of slots exceeding 500 us TTI deadline


@dataclass
class RANTelemetry:
    epoch_id: int
    bandwidth_mhz: int
    total_prbs: int          # B_max = 273 PRBs for 100 MHz 5G NR (mu=1, 30 kHz SCS)
    tti_deadline_us: float   # 500.0 us for mu=1
    slices: Dict[str, SliceMetrics]
    gpu: GPUState

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ControlAction:
    prb_alloc: Dict[str, int]   # Slice name -> allocated PRBs
    max_mcs: int                # Cap on MCS index in [0, 28]
    alpha_l1: float             # Target CUDA MPS fraction for L1 in [0.15, 0.95]
    codelet_src: Optional[str] = None

    @property
    def total_prbs(self) -> int:
        return sum(max(0, int(v)) for v in self.prb_alloc.values())


@dataclass
class VerificationReport:
    certified: bool
    passed_ast: bool
    passed_envelope: bool
    passed_shadow: bool
    tti_deadline_us: float
    predicted_mean_us: float
    predicted_tail_us: float
    violation_margin_us: float
    sensitivities: Dict[str, float] = field(default_factory=dict)
    recommended_min_alpha: Optional[float] = None
    recommended_max_prb: Optional[int] = None
    ast_errors: List[str] = field(default_factory=list)
    shadow_errors: List[str] = field(default_factory=list)
    diagnostic_feedback: str = ""
    verifier_overhead_us: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
