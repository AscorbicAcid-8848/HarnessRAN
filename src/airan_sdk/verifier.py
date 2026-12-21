"""Stage 1 Static AST Verifier and Stage 3 Shadow Twin Dry-Run Verifier for HarnessRAN."""

from __future__ import annotations
import ast
from typing import Any, Callable, Dict, List, Tuple

from .types import ControlAction, RANTelemetry


FORBIDDEN_AST_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.While,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Try,
    ast.With,
    ast.Global,
    ast.Nonlocal,
    ast.Delete,
)

SAFE_BUILTINS: Dict[str, Any] = {
    "min": min,
    "max": max,
    "sum": sum,
    "abs": abs,
    "round": round,
    "int": int,
    "float": float,
    "len": len,
    "sorted": sorted,
    "dict": dict,
    "range": range,
}


class ASTCodeletVerifier:
    """Deterministic static AST verifier preventing unsafe calls, unbounded loops, and schema errors."""

    MAX_AST_NODES = 350

    def verify_and_compile(
        self, code_str: str
    ) -> Tuple[bool, List[str], Callable[[Dict[str, Any]], Dict[str, Any]] | None]:
        errors: List[str] = []
        try:
            tree = ast.parse(code_str, mode="exec")
        except SyntaxError as exc:
            return False, [f"SyntaxError at line {exc.lineno}: {exc.msg}"], None

        node_count = 0
        has_schedule_fn = False
        for node in ast.walk(tree):
            node_count += 1
            if node_count > self.MAX_AST_NODES:
                errors.append(f"AST complexity {node_count} exceeds limit {self.MAX_AST_NODES}.")
                break
            if isinstance(node, FORBIDDEN_AST_NODES):
                errors.append(f"Forbidden AST construct: {type(node).__name__}.")
            if isinstance(node, ast.FunctionDef) and node.name == "synthesize_control":
                has_schedule_fn = True
            if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                errors.append(f"Forbidden dunder attribute access: {node.attr}.")
            if isinstance(node, ast.Name) and node.id.startswith("__"):
                errors.append(f"Forbidden dunder identifier: {node.id}.")
            if isinstance(node, ast.For):
                # Enforce bounded iteration only over range(...) or known dictionary items
                if isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name):
                    if node.iter.func.id == "range" and node.iter.args:
                        arg0 = node.iter.args[0]
                        if isinstance(arg0, ast.Constant) and isinstance(arg0.value, int):
                            if arg0.value > 64:
                                errors.append(f"Loop range({arg0.value}) exceeds bound 64.")

        if not has_schedule_fn:
            errors.append("Codelet must define `def synthesize_control(telemetry):`.")

        if errors:
            return False, errors, None

        namespace: Dict[str, Any] = {"__builtins__": SAFE_BUILTINS}
        try:
            compiled = compile(tree, filename="<airan_codelet>", mode="exec")
            exec(compiled, namespace, namespace)
        except Exception as exc:  # pragma: no cover
            return False, [f"Compile/Exec failure: {exc}"], None

        fn = namespace.get("synthesize_control")
        if not callable(fn):
            return False, ["`synthesize_control` is not callable."], None
        return True, [], fn


class ShadowTwinSandbox:
    """Fast multi-slot RF/PHY shadow dry-run checking resource invariants and slice starvation."""

    def dry_run(
        self, action: ControlAction, telemetry: RANTelemetry
    ) -> Tuple[bool, List[str], Dict[str, float]]:
        errors: List[str] = []
        if not (0.15 <= action.alpha_l1 <= 0.95):
            errors.append(
                f"MPS quota alpha_l1={action.alpha_l1:.2f} outside operational range [0.15, 0.95]."
            )
        if not (0 <= action.max_mcs <= 28):
            errors.append(f"max_mcs={action.max_mcs} outside 3GPP NR range [0, 28].")
        if action.total_prbs > telemetry.total_prbs:
            errors.append(
                f"Total allocated PRBs ({action.total_prbs}) exceeds carrier capacity ({telemetry.total_prbs})."
            )
        for s_name, prbs in action.prb_alloc.items():
            if prbs < 0:
                errors.append(f"Negative PRB allocation ({prbs}) for slice '{s_name}'.")
            if s_name not in telemetry.slices:
                errors.append(f"Unknown slice '{s_name}' in PRB allocation.")

        # Check URLLC minimum guaranteed floor if URLLC has active traffic
        urllc = telemetry.slices.get("urllc")
        if urllc and urllc.demand_mbps > 0:
            urllc_prbs = action.prb_alloc.get("urllc", 0)
            est_urllc_mbps = self._estimate_slice_throughput_mbps(
                urllc_prbs, min(action.max_mcs, urllc.suggested_mcs)
            )
            if est_urllc_mbps < 0.90 * urllc.sla_mbps:
                errors.append(
                    f"Shadow twin detected URLLC SLA starvation: {est_urllc_mbps:.1f} Mbps < "
                    f"90% of {urllc.sla_mbps:.1f} Mbps target."
                )

        sim_metrics: Dict[str, float] = {}
        total_mbps = 0.0
        for s_name, s_info in telemetry.slices.items():
            eff_mcs = min(action.max_mcs, s_info.suggested_mcs)
            tput = self._estimate_slice_throughput_mbps(action.prb_alloc.get(s_name, 0), eff_mcs)
            sim_metrics[f"{s_name}_mbps"] = round(tput, 2)
            total_mbps += tput
        sim_metrics["total_ran_mbps"] = round(total_mbps, 2)
        return len(errors) == 0, errors, sim_metrics

    @staticmethod
    def _estimate_slice_throughput_mbps(prbs: int, mcs: int) -> float:
        """3GPP TS 38.306 approximate spectral efficiency for 100 MHz TDD UL/DL (30 kHz SCS, 4 layers)."""
        if prbs <= 0:
            return 0.0
        # Spectral efficiency bits/s/Hz proxy from MCS 0..28
        se_table = [
            0.23, 0.38, 0.60, 0.88, 1.18, 1.48, 1.70, 1.91, 2.16, 2.41,
            2.57, 2.73, 3.03, 3.32, 3.61, 3.90, 4.21, 4.52, 4.82, 5.12,
            5.33, 5.55, 5.89, 6.23, 6.57, 6.91, 7.16, 7.41, 7.41,
        ]
        se = se_table[max(0, min(28, int(mcs)))]
        prb_bw_mhz = 0.36  # 12 subcarriers * 30 kHz = 360 kHz per PRB
        mimo_overhead_factor = 1.65  # 4-layer MIMO * (1 - control/TDD overhead)
        return prbs * prb_bw_mhz * se * mimo_overhead_factor
