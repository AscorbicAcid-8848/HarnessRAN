"""End-to-End Quickstart: Protocol Decoding -> Verifier-Guided Agent Synthesis -> Wire Encoding.

Runs anywhere (CPU or GPU) using the RTX 4090 D conformal-calibrated envelope parameters.
"""

from __future__ import annotations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from airan_sdk import (
    A1PolicyIntent,
    AnalyticalDeadlineEnvelope,
    CUDAMPSComputeAdapter,
    EnvelopeParams,
    GPUState,
    HarnessRANRuntime,
    InRANE3CodeletAdapter,
    ORANE2Adapter,
    SCF5GFAPIAdapter,
)
from airan_sdk.agent_loop import AutonomousRANAgent


def main() -> None:
    # 1. Load conformal-calibrated Non-MIG RTX 4090 D envelope parameters
    cal_path = ROOT / "results" / "calibrated_envelope_rtx4090d.json"
    params = EnvelopeParams.load(cal_path) if cal_path.exists() else EnvelopeParams()
    envelope = AnalyticalDeadlineEnvelope(params=params, epsilon=5e-3)

    # 2. Decode Northbound O-RAN A1-P Intent + Southbound O-RAN E2SM-KPM v3.0 Indication
    a1_intent = A1PolicyIntent(
        policy_id="A1-POL-URLLC-AI-01",
        slice_sla_mbps={"urllc": 80.0, "embb": 210.0},
        tti_deadline_us=500.0,
    )
    e2_kpm_indication = {
        "granularityPeriodId": 42,
        "carrierBwMhz": 100,
        "carrierMaxPrb": 273,
        "measData": [
            {"sNSSAI": "urllc", "RRC.ConnMean": 6, "DRB.UEThpUl.DemandMbps": 88.0, "UL.SINR.MeanDb": 17.5},
            {"sNSSAI": "embb", "RRC.ConnMean": 18, "DRB.UEThpUl.DemandMbps": 340.0, "UL.SINR.MeanDb": 23.5},
        ],
    }
    gpu_state = GPUState(
        gpu_name="NVIDIA GeForce RTX 4090 D",
        total_sms=114,
        mig_supported=False,
        alpha_l1=0.45,
        alpha_ai=0.55,
        ai_concurrency=32,
        ai_tps=1948.0,
        l1_mean_us=410.0,
        l1_p99_us=465.0,
        violation_rate=0.0,
    )
    telemetry = ORANE2Adapter.decode_kpm_indication(e2_kpm_indication, gpu_state, a1_intent)

    # 3. Synthesize & Certify Control Codelet via HarnessRAN Verifier-in-the-Loop
    runtime = HarnessRANRuntime(envelope=envelope, mode="harnessran")
    agent = AutonomousRANAgent(runtime=runtime, max_iters=4)
    trace = agent.synthesize_and_deploy(telemetry)

    print(f"=== HarnessRAN Verifier-in-the-Loop Synthesis ({trace.iterations} iterations) ===")
    for step in trace.history:
        status = "CERTIFIED" if step["certified"] else "REJECTED"
        print(f"  [Iter {step['iter']}] {status} | TailBound={step['predicted_tail_us']:.1f} us | {step['feedback']}")

    # 4. Translate Certified Action into O-RAN E2SM-RC, E3AP dApp, SCF 5G FAPI P7 & CUDA MPS IPC
    act = trace.final_action
    tail_us = trace.history[-1]["predicted_tail_us"]
    print("\n=== Downlink Standard Protocol Payloads ===")
    print("[O-RAN E2SM-RC v2.0]:", json.dumps(ORANE2Adapter.encode_rc_control_request(act), indent=2))
    print("[O-RAN nGRG E3AP dApp]:", json.dumps(InRANE3CodeletAdapter.build_e3_deploy_pdu(act, tail_us), indent=2))
    print("[SCF 5G FAPI P7 UL_TTI.request]:", json.dumps(SCF5GFAPIAdapter.build_ul_tti_request(100, 7, act, telemetry), indent=2))
    print("[NVIDIA CUDA MPS IPC]:", json.dumps(CUDAMPSComputeAdapter.format_mps_ipc_commands(act, l1_server_pid=18420, ai_server_pid=18421), indent=2))


if __name__ == "__main__":
    main()
