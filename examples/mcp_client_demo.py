"""Minimal JSON-RPC 2.0 MCP Client Demonstration against AIRANMCPServer."""

from __future__ import annotations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from airan_sdk.mcp_server import AIRANMCPServer


def main() -> None:
    cal_path = ROOT / "results" / "calibrated_envelope_rtx4090d.json"
    server = AIRANMCPServer(envelope_path=str(cal_path) if cal_path.exists() else None)

    print("1. MCP initialize ->", json.dumps(server.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"})))
    tools = server.handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]
    print("2. MCP tools/list ->", [t["name"] for t in tools])

    unsafe_codelet = """
def synthesize_control(telemetry):
    return {'prb_alloc': {'urllc': 70, 'embb': 200}, 'max_mcs': 26, 'alpha_l1': 0.35}
"""
    res = server.handle_rpc(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "ran_control_deploy_codelet", "arguments": {"codelet_src": unsafe_codelet}},
        }
    )
    print("3. Unsafe Codelet Guardrail Response:\n", res["result"]["content"][0]["text"])


if __name__ == "__main__":
    main()
