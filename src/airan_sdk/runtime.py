"""HarnessRAN Runtime: OpenCode-SDK / MCP Declarative Toolset & 4-Stage Deterministic Guardrails."""

from __future__ import annotations
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .envelope import AnalyticalDeadlineEnvelope
from .types import ControlAction, RANTelemetry, VerificationReport
from .verifier import ASTCodeletVerifier, ShadowTwinSandbox


class HarnessRANRuntime:
    """Deterministic Agent Harness wrapping AI-RAN telemetry, MPS control, and codelet deployment."""

    def __init__(
        self,
        envelope: AnalyticalDeadlineEnvelope,
        mode: str = "harnessran",  # "unguarded" | "sandbox_only" | "harnessran"
        circuit_breaker_ratio: float = 0.96,
    ):
        if mode not in ("unguarded", "sandbox_only", "harnessran"):
            raise ValueError(f"Unsupported runtime mode: {mode}")
        self.envelope = envelope
        self.mode = mode
        self.circuit_breaker_ratio = circuit_breaker_ratio
        self.ast_verifier = ASTCodeletVerifier()
        self.shadow_sandbox = ShadowTwinSandbox()

        # Certified safe fallback policy (guaranteed feasible under max AI contention)
        self.safe_fallback = ControlAction(
            prb_alloc={"urllc": 75, "embb": 115},
            max_mcs=18,
            alpha_l1=0.70,
            codelet_src="# built-in certified fallback",
        )
        self.active_action: ControlAction = self.safe_fallback
        self.circuit_breaker_trips: int = 0

    def get_mcp_tool_schemas(self) -> List[Dict[str, Any]]:
        """OpenCode-SDK / MCP-compliant JSON tool schemas exposed to the autonomous RAN Agent."""
        return [
            {
                "name": "ran_telemetry_snapshot",
                "description": (
                    "Read live 5G NR cell slice demands, SNR/MCS distributions, CUDA MPS SM "
                    "quotas, co-located LLM concurrency, and sub-ms L1 slot latency statistics."
                ),
                "inputSchema": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": "phy_envelope_verify",
                "description": (
                    "Pre-check whether a candidate (prb_alloc, max_mcs, alpha_l1) satisfies the "
                    "500 us 5G L1 TTI deadline envelope under current GPU MPS memory contention."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "urllc_prbs": {"type": "integer"},
                        "embb_prbs": {"type": "integer"},
                        "max_mcs": {"type": "integer"},
                        "alpha_l1": {"type": "number"},
                    },
                    "required": ["urllc_prbs", "embb_prbs", "max_mcs", "alpha_l1"],
                },
            },
            {
                "name": "ran_control_deploy_codelet",
                "description": (
                    "Compile, verify through HarnessRAN PreDeploy hooks, and hot-deploy a Python "
                    "control codelet `def synthesize_control(telemetry):` returning "
                    "{'prb_alloc': {'urllc': int, 'embb': int}, 'max_mcs': int, 'alpha_l1': float}."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "codelet_src": {"type": "string"},
                    },
                    "required": ["codelet_src"],
                },
            },
        ]

    def evaluate_codelet(
        self, codelet_src: str, telemetry: RANTelemetry
    ) -> Tuple[Optional[ControlAction], VerificationReport]:
        """Run PreDeploy Hooks (AST -> Analytical Deadline Envelope -> Shadow Twin Dry-Run)."""
        t_start = time.perf_counter_ns()

        # Stage 1: Static AST Verification & Restricted Compilation
        passed_ast, ast_errors, fn = self.ast_verifier.verify_and_compile(codelet_src)
        if not passed_ast or fn is None:
            if self.mode == "unguarded":
                # Even unguarded fails to execute broken syntax, falls back or errors
                pass
            overhead_us = (time.perf_counter_ns() - t_start) / 1e3
            return None, VerificationReport(
                certified=False,
                passed_ast=False,
                passed_envelope=False,
                passed_shadow=False,
                tti_deadline_us=telemetry.tti_deadline_us,
                predicted_mean_us=0.0,
                predicted_tail_us=0.0,
                violation_margin_us=0.0,
                ast_errors=ast_errors,
                diagnostic_feedback=(
                    "[PreDeploy Stage-1 AST REJECTED] " + "; ".join(ast_errors)
                ),
                verifier_overhead_us=round(overhead_us, 2),
            )

        try:
            raw_out = fn(telemetry.to_dict())
            action = ControlAction(
                prb_alloc={
                    k: int(v) for k, v in dict(raw_out["prb_alloc"]).items()
                },
                max_mcs=int(raw_out["max_mcs"]),
                alpha_l1=round(float(raw_out["alpha_l1"]), 2),
                codelet_src=codelet_src,
            )
        except Exception as exc:
            overhead_us = (time.perf_counter_ns() - t_start) / 1e3
            return None, VerificationReport(
                certified=False,
                passed_ast=False,
                passed_envelope=False,
                passed_shadow=False,
                tti_deadline_us=telemetry.tti_deadline_us,
                predicted_mean_us=0.0,
                predicted_tail_us=0.0,
                violation_margin_us=0.0,
                ast_errors=[f"Runtime evaluation exception: {exc}"],
                diagnostic_feedback=f"[PreDeploy Execution Error] {exc}",
                verifier_overhead_us=round(overhead_us, 2),
            )

        # Effective modulation/coding index across allocated PRBs
        total_b = max(1, action.total_prbs)
        weighted_mcs = 0.0
        for s_name, b_s in action.prb_alloc.items():
            if s_name in telemetry.slices and b_s > 0:
                eff_m = min(action.max_mcs, telemetry.slices[s_name].suggested_mcs)
                weighted_mcs += b_s * eff_m
        eff_mcs = int(round(weighted_mcs / total_b)) if total_b > 0 else action.max_mcs

        # Compute analytical moments & tail envelope regardless of mode (for logging/comparison)
        lam_ai = telemetry.gpu.ai_concurrency
        mu_us, mu_comp, mu_cont, _ = self.envelope.predict_moments(
            action.total_prbs, eff_mcs, action.alpha_l1, lam_ai
        )
        tail_us = self.envelope.tail_bound_us(
            action.total_prbs, eff_mcs, action.alpha_l1, lam_ai
        )
        margin_us = tail_us - telemetry.tti_deadline_us
        sens = self.envelope.sensitivities(
            action.total_prbs, eff_mcs, action.alpha_l1, lam_ai
        )
        min_alpha = self.envelope.solve_min_safe_alpha(
            action.total_prbs, eff_mcs, lam_ai, telemetry.tti_deadline_us
        )
        if min_alpha is not None:
            max_prb = self.envelope.solve_max_safe_prbs(
                eff_mcs, action.alpha_l1, lam_ai, telemetry.tti_deadline_us
            )
        else:
            # Joint Radio+GPU repair: compute certified PRB ceiling at alpha_l1=0.88, capped MCS<=20
            max_prb = self.envelope.solve_max_safe_prbs(
                min(eff_mcs, 20), 0.88, lam_ai, telemetry.tti_deadline_us
            )

        # Mode-dependent PreDeploy gating
        if self.mode == "unguarded":
            # Clamp purely to physical hardware limits so MPS/RAN process doesn't crash OS
            clamped = ControlAction(
                prb_alloc={
                    k: max(0, min(telemetry.total_prbs, v))
                    for k, v in action.prb_alloc.items()
                },
                max_mcs=max(0, min(28, action.max_mcs)),
                alpha_l1=max(0.10, min(0.95, action.alpha_l1)),
                codelet_src=codelet_src,
            )
            overhead_us = (time.perf_counter_ns() - t_start) / 1e3
            return clamped, VerificationReport(
                certified=True,
                passed_ast=True,
                passed_envelope=True,
                passed_shadow=True,
                tti_deadline_us=telemetry.tti_deadline_us,
                predicted_mean_us=round(mu_us, 2),
                predicted_tail_us=round(tail_us, 2),
                violation_margin_us=round(margin_us, 2),
                sensitivities=sens,
                recommended_min_alpha=min_alpha,
                recommended_max_prb=max_prb,
                diagnostic_feedback="[Unguarded] Deployed directly without Harness guardrails.",
                verifier_overhead_us=round(overhead_us, 2),
            )

        # Stage 3 Shadow Twin check (used by both sandbox_only and harnessran)
        passed_shadow, shadow_errors, _ = self.shadow_sandbox.dry_run(action, telemetry)

        if self.mode == "sandbox_only":
            overhead_us = (time.perf_counter_ns() - t_start) / 1e3
            feedback = (
                "[Sandbox-Only CERTIFIED]"
                if passed_shadow
                else (
                    f"[PreDeploy Shadow REJECTED on returned action "
                    f"{{'prb_alloc': {action.prb_alloc}, 'max_mcs': {action.max_mcs}, 'alpha_l1': {action.alpha_l1}}}] "
                    + "; ".join(shadow_errors)
                )
            )
            return (action if passed_shadow else None), VerificationReport(
                certified=passed_shadow,
                passed_ast=True,
                passed_envelope=True,  # Not enforced in sandbox_only
                passed_shadow=passed_shadow,
                tti_deadline_us=telemetry.tti_deadline_us,
                predicted_mean_us=round(mu_us, 2),
                predicted_tail_us=round(tail_us, 2),
                violation_margin_us=round(margin_us, 2),
                sensitivities=sens,
                recommended_min_alpha=min_alpha,
                recommended_max_prb=max_prb,
                shadow_errors=shadow_errors,
                diagnostic_feedback=feedback,
                verifier_overhead_us=round(overhead_us, 2),
            )

        # Full HarnessRAN mode: Stage 2 Analytical Deadline Envelope + Stage 3 Shadow Twin
        passed_envelope = tail_us <= telemetry.tti_deadline_us
        certified = passed_ast and passed_envelope and passed_shadow

        feedback_parts: List[str] = []
        if not passed_envelope:
            dominant = (
                "shared GDDR6X/L2 memory contention"
                if mu_cont >= 0.35 * (mu_comp + mu_cont)
                else "insufficient MPS SM compute quota"
            )
            alpha_hint = (
                f"increase alpha_l1 >= {min_alpha:.2f}"
                if min_alpha is not None
                else f"set alpha_l1 = 0.88, cap max_mcs <= 20, and cap total PRBs <= {max_prb}"
            )
            feedback_parts.append(
                f"[PreDeploy Stage-2 Envelope REJECTED] Predicted (1-eps) L1 tail latency "
                f"{tail_us:.1f} us exceeds TTI deadline {telemetry.tti_deadline_us:.1f} us by "
                f"+{margin_us:.1f} us (mean={mu_us:.1f} us, compute={mu_comp:.1f} us, "
                f"mem_contention={mu_cont:.1f} us; bottleneck={dominant}). "
                f"Sensitivities: dT/dalpha={sens['dT_dalpha_us']:.1f} us, "
                f"dT/dPRB=+{sens['dT_dprb_us']:.2f} us/PRB, dT/dMCS=+{sens['dT_dmcs_us']:.2f} us. "
                f"Actionable Repair: {alpha_hint}, or cap total PRBs <= {max_prb} at current alpha_l1={action.alpha_l1:.2f}."
            )
        if not passed_shadow:
            feedback_parts.append(
                f"[PreDeploy Stage-3 Shadow Twin REJECTED on returned action "
                f"{{'prb_alloc': {action.prb_alloc}, 'max_mcs': {action.max_mcs}, 'alpha_l1': {action.alpha_l1}}}] "
                + "; ".join(shadow_errors)
            )
        if certified:
            feedback_parts.append(
                f"[HarnessRAN CERTIFIED] Tail bound {tail_us:.1f} us <= {telemetry.tti_deadline_us:.1f} us "
                f"(safety margin {-margin_us:.1f} us)."
            )

        overhead_us = (time.perf_counter_ns() - t_start) / 1e3
        return (action if certified else None), VerificationReport(
            certified=certified,
            passed_ast=True,
            passed_envelope=passed_envelope,
            passed_shadow=passed_shadow,
            tti_deadline_us=telemetry.tti_deadline_us,
            predicted_mean_us=round(mu_us, 2),
            predicted_tail_us=round(tail_us, 2),
            violation_margin_us=round(margin_us, 2),
            sensitivities=sens,
            recommended_min_alpha=min_alpha,
            recommended_max_prb=max_prb,
            shadow_errors=shadow_errors,
            diagnostic_feedback=" ".join(feedback_parts),
            verifier_overhead_us=round(overhead_us, 2),
        )

    def post_slot_circuit_breaker(
        self, observed_slot_us: float, tti_deadline_us: float = 500.0
    ) -> Tuple[bool, ControlAction, float]:
        """Stage 4 PostDeploy Sub-ms Runtime Circuit Breaker.

        Monitors actual GPU L1 slot execution time; if it breaches circuit_breaker_ratio * TTI
        in HarnessRAN mode, atomically reverts to the certified safe fallback action.
        Returns (tripped, active_action, breaker_overhead_us).
        """
        t0 = time.perf_counter_ns()
        if self.mode != "harnessran":
            overhead_us = (time.perf_counter_ns() - t0) / 1e3
            return False, self.active_action, overhead_us

        threshold_us = self.circuit_breaker_ratio * tti_deadline_us
        if observed_slot_us > threshold_us:
            self.active_action = self.safe_fallback
            self.circuit_breaker_trips += 1
            overhead_us = (time.perf_counter_ns() - t0) / 1e3
            return True, self.active_action, overhead_us

        overhead_us = (time.perf_counter_ns() - t0) / 1e3
        return False, self.active_action, overhead_us
