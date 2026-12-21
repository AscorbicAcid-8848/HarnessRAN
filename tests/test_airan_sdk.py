"""Unit tests for airan-sdk guardrails, conformal envelope, MCP server, and AI-RAN protocol adapters."""

from __future__ import annotations
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from airan_sdk import (
    A1PolicyIntent,
    AnalyticalDeadlineEnvelope,
    ASTCodeletVerifier,
    ControlAction,
    CUDAMPSComputeAdapter,
    EnvelopeParams,
    GPUState,
    HarnessRANRuntime,
    InRANE3CodeletAdapter,
    ORANE2Adapter,
    SCF5GFAPIAdapter,
)
from airan_sdk.agent_loop import AutonomousRANAgent
from airan_sdk.mcp_server import AIRANMCPServer


class TestAIRANSDK(unittest.TestCase):
    def setUp(self) -> None:
        cal_path = ROOT / "results" / "calibrated_envelope_rtx4090d.json"
        self.params = EnvelopeParams.load(cal_path) if cal_path.exists() else EnvelopeParams()
        self.envelope = AnalyticalDeadlineEnvelope(params=self.params, epsilon=5e-3)
        self.a1 = A1PolicyIntent("POL-1", {"urllc": 75.0, "embb": 180.0})
        self.gpu = GPUState("RTX 4090 D", 114, False, 0.50, 0.50, 32, 1800.0, 340.0, 420.0, 0.0)
        self.telemetry = ORANE2Adapter.decode_kpm_indication(
            {
                "granularityPeriodId": 1,
                "carrierBwMhz": 100,
                "carrierMaxPrb": 273,
                "measData": [
                    {"sNSSAI": "urllc", "RRC.ConnMean": 6, "DRB.UEThpUl.DemandMbps": 85.0, "UL.SINR.MeanDb": 18.0},
                    {"sNSSAI": "embb", "RRC.ConnMean": 16, "DRB.UEThpUl.DemandMbps": 320.0, "UL.SINR.MeanDb": 22.5},
                ],
            },
            self.gpu,
            self.a1,
        )

    def test_stage1_ast_blocks_unsafe_code(self) -> None:
        verifier = ASTCodeletVerifier()
        ok_imp, errs_imp, _ = verifier.verify_and_compile(
            "import os\ndef synthesize_control(telemetry): return {}"
        )
        self.assertFalse(ok_imp)
        self.assertTrue(any("Import" in e for e in errs_imp))

        ok_loop, errs_loop, _ = verifier.verify_and_compile(
            "def synthesize_control(telemetry):\n  while True: pass"
        )
        self.assertFalse(ok_loop)
        self.assertTrue(any("While" in e for e in errs_loop))

    def test_stage2_envelope_monotonicity_and_bisection(self) -> None:
        t_low_alpha = self.envelope.tail_bound_us(240, 22, 0.35, 32)
        t_hi_alpha = self.envelope.tail_bound_us(240, 22, 0.85, 32)
        self.assertGreater(t_low_alpha, t_hi_alpha)
        min_a = self.envelope.solve_min_safe_alpha(180, 18, 16, 500.0)
        self.assertIsNotNone(min_a)
        self.assertLessEqual(self.envelope.tail_bound_us(180, 18, float(min_a), 16), 500.0)

    def test_verifier_in_the_loop_convergence_and_breaker(self) -> None:
        rt = HarnessRANRuntime(self.envelope, mode="harnessran")
        agent = AutonomousRANAgent(rt, max_iters=4)
        syn = agent.synthesize_and_deploy(self.telemetry)
        self.assertTrue(syn.certified)
        self.assertLessEqual(syn.iterations, 3)

        tripped, fb_action, _ = rt.post_slot_circuit_breaker(495.0, 500.0)
        self.assertTrue(tripped)
        self.assertEqual(fb_action, rt.safe_fallback)

    def test_protocol_adapters_and_mcp_server(self) -> None:
        act = ControlAction(prb_alloc={"urllc": 60, "embb": 160}, max_mcs=20, alpha_l1=0.75, codelet_src="def synthesize_control(t): pass")
        rc_pdu = ORANE2Adapter.encode_rc_control_request(act)
        self.assertEqual(rc_pdu["ricControlMessage"]["totalScheduledPrbs"], 220)

        e3_pdu = InRANE3CodeletAdapter.build_e3_deploy_pdu(act, 452.3)
        self.assertEqual(e3_pdu["protocol"], "O-RAN.nGRG.E3AP-dApp-v1")

        fapi_pdu = SCF5GFAPIAdapter.build_ul_tti_request(12, 5, act, self.telemetry)
        self.assertEqual(fapi_pdu["msgId"], "UL_TTI.request")
        self.assertEqual(len(fapi_pdu["pdus"]), 2)

        mps_ipc = CUDAMPSComputeAdapter.format_mps_ipc_commands(act, 1001, 1002)
        self.assertEqual(mps_ipc["l1SmPercentage"], 75)
        self.assertEqual(mps_ipc["aiSmPercentage"], 25)

        srv = AIRANMCPServer()
        tools_resp = srv.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        self.assertEqual(len(tools_resp["result"]["tools"]), 3)


if __name__ == "__main__":
    unittest.main()
