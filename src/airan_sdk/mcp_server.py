"""Standard JSON-RPC 2.0 MCP Server exposing airan-sdk & HarnessRAN to OpenCode / Coding Agents.

Allows any OpenCode SDK client, Claude Agent, or MCP host to inspect AI-RAN telemetry,
verify physical-layer 0.5 ms TTI deadline envelopes, and deploy certified control codelets
with deterministic PreDeploy and PostDeploy guardrails.
"""

from __future__ import annotations
import json
import sys
from pathlib import Path
from typing import Any, Dict

from .envelope import AnalyticalDeadlineEnvelope, EnvelopeParams
from .runtime import HarnessRANRuntime
from .types import GPUState, RANTelemetry, SliceMetrics


class AIRANMCPServer:
    """Stdio JSON-RPC 2.0 Model Context Protocol (MCP) server for HarnessRAN."""

    def __init__(self, envelope_path: str | None = None, mode: str = "harnessran"):
        if envelope_path and Path(envelope_path).exists():
            params = EnvelopeParams.load(envelope_path)
        else:
            params = EnvelopeParams()
        self.envelope = AnalyticalDeadlineEnvelope(params=params, epsilon=5e-3)
        self.runtime = HarnessRANRuntime(self.envelope, mode=mode)
        self.telemetry = RANTelemetry(
            epoch_id=1,
            bandwidth_mhz=100,
            total_prbs=273,
            tti_deadline_us=500.0,
            slices={
                "urllc": SliceMetrics("urllc", 6, 80.0, 75.0, 18.5, 18, 3.0),
                "embb": SliceMetrics("embb", 18, 350.0, 210.0, 22.0, 26, 1.0),
            },
            gpu=GPUState(
                gpu_name="NVIDIA GeForce RTX 4090 D",
                total_sms=114,
                mig_supported=False,
                alpha_l1=0.50,
                alpha_ai=0.50,
                ai_concurrency=24,
                ai_tps=1180.0,
                l1_mean_us=285.0,
                l1_p99_us=395.0,
                violation_rate=0.0,
            ),
        )

    def handle_rpc(self, req: Dict[str, Any]) -> Dict[str, Any]:
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params", {}) or {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "airan-sdk-harness", "version": "0.1.0"},
                    "capabilities": {"tools": {}},
                },
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.runtime.get_mcp_tool_schemas()},
            }

        if method == "tools/call":
            name = params.get("name")
            args = params.get("arguments", {}) or {}
            result_payload = self._dispatch_tool(name, args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {"type": "text", "text": json.dumps(result_payload, indent=2)}
                    ]
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _dispatch_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "ran_telemetry_snapshot":
            return self.telemetry.to_dict()

        if name == "phy_envelope_verify":
            u_b = int(args["urllc_prbs"])
            e_b = int(args["embb_prbs"])
            tot_b = max(1, u_b + e_b)
            max_m = int(args["max_mcs"])
            alpha = float(args["alpha_l1"])
            eff_m = int(
                round(
                    (
                        u_b * min(max_m, self.telemetry.slices["urllc"].suggested_mcs)
                        + e_b * min(max_m, self.telemetry.slices["embb"].suggested_mcs)
                    )
                    / tot_b
                )
            )
            lam = self.telemetry.gpu.ai_concurrency
            mu_us, mu_comp, mu_cont, _ = self.envelope.predict_moments(tot_b, eff_m, alpha, lam)
            tail_us = self.envelope.tail_bound_us(tot_b, eff_m, alpha, lam)
            min_a = self.envelope.solve_min_safe_alpha(
                tot_b, eff_m, lam, self.telemetry.tti_deadline_us
            )
            return {
                "certified": tail_us <= self.telemetry.tti_deadline_us,
                "predicted_mean_us": round(mu_us, 2),
                "compute_us": round(mu_comp, 2),
                "memory_contention_us": round(mu_cont, 2),
                "predicted_tail_us": round(tail_us, 2),
                "tti_deadline_us": self.telemetry.tti_deadline_us,
                "recommended_min_alpha": min_a,
            }

        if name == "ran_control_deploy_codelet":
            code_src = str(args["codelet_src"])
            action, report = self.runtime.evaluate_codelet(code_src, self.telemetry)
            if report.certified and action is not None:
                self.runtime.active_action = action
                self.telemetry.gpu.alpha_l1 = action.alpha_l1
                self.telemetry.gpu.alpha_ai = round(1.0 - action.alpha_l1, 2)
            return report.to_dict()

        return {"error": f"Unknown tool: {name}"}


def main() -> None:
    server = AIRANMCPServer()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if "id" not in req:
            continue  # JSON-RPC notification
        resp = server.handle_rpc(req)
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
