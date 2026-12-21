"""Standard AI-RAN / O-RAN / 3GPP SCF FAPI / NVIDIA CUDA MPS Protocol Adapters for airan-sdk.

Bridges airan-sdk's declarative MCP primitives and certified ControlAction objects with:
  1) O-RAN WG2 A1-P Policy & WG3 E2 Interface (`E2SM-KPM v3.0` telemetry, `E2SM-RC v2.0` Style-2 control)
  2) O-RAN nGRG E3 / dApp & `jbpf` In-RAN Real-Time Codelet Lifecycle Messages (< 1 ms)
  3) Small Cell Forum (SCF 222.10.04) 5G FAPI `P7` MAC-PHY Slot Descriptors (`UL_TTI.request`)
  4) NVIDIA CUDA Multi-Process Service (`nvidia-cuda-mps-control`) IPC Commands
"""

from __future__ import annotations
from dataclasses import dataclass
import hashlib
import time
from typing import Any, Dict, List

from .types import ControlAction, GPUState, RANTelemetry, SliceMetrics


@dataclass
class A1PolicyIntent:
    """O-RAN WG2 A1-P Non-RT RIC -> Near-RT RIC Policy Object."""

    policy_id: str
    slice_sla_mbps: Dict[str, float]
    tti_deadline_us: float = 500.0
    max_violation_prob: float = 5e-3
    ai_utility_weight: float = 0.25


class ORANE2Adapter:
    """Translator for O-RAN WG3 E2AP (`E2SM-KPM v3.0` Indications & `E2SM-RC v2.0` Control)."""

    E2SM_KPM_OID = "1.3.6.1.4.1.53148.1.2.2.2"
    E2SM_RC_OID = "1.3.6.1.4.1.53148.1.1.2.3"

    @classmethod
    def decode_kpm_indication(
        cls, e2_kpm_pdu: Dict[str, Any], gpu_state: GPUState, a1_intent: A1PolicyIntent
    ) -> RANTelemetry:
        """Decode an E2SM-KPM v3.0 Format-3 Per-Slice Measurement Indication into `RANTelemetry`."""
        meas_list: List[Dict[str, Any]] = e2_kpm_pdu.get("measData", [])
        slices: Dict[str, SliceMetrics] = {}
        for item in meas_list:
            s_name = str(item["sNSSAI"]).lower()
            snr_db = float(item.get("UL.SINR.MeanDb", 18.0))
            # Map SINR (dB) -> 3GPP TS 38.214 64QAM/256QAM MCS suggestion
            suggested_mcs = max(4, min(27, int(round(0.95 * snr_db + 1.5))))
            slices[s_name] = SliceMetrics(
                name=s_name,
                active_ues=int(item.get("RRC.ConnMean", 4)),
                demand_mbps=float(item.get("DRB.UEThpUl.DemandMbps", 50.0)),
                sla_mbps=float(a1_intent.slice_sla_mbps.get(s_name, 25.0)),
                mean_snr_db=snr_db,
                suggested_mcs=suggested_mcs,
                priority_weight=3.0 if s_name == "urllc" else 1.0,
            )

        return RANTelemetry(
            epoch_id=int(e2_kpm_pdu.get("granularityPeriodId", 1)),
            bandwidth_mhz=int(e2_kpm_pdu.get("carrierBwMhz", 100)),
            total_prbs=int(e2_kpm_pdu.get("carrierMaxPrb", 273)),
            tti_deadline_us=a1_intent.tti_deadline_us,
            slices=slices,
            gpu=gpu_state,
        )

    @classmethod
    def encode_rc_control_request(
        cls, action: ControlAction, ran_func_id: int = 3
    ) -> Dict[str, Any]:
        """Encode a certified `ControlAction` into an O-RAN E2SM-RC v2.0 Style-2 Control Request."""
        slice_quotas = [
            {
                "sNSSAI": s_name,
                "minPrbPolicyRatio": prbs,
                "maxPrbPolicyRatio": prbs,
                "maxMcsIndex": action.max_mcs,
            }
            for s_name, prbs in action.prb_alloc.items()
        ]
        return {
            "protocol": "O-RAN.WG3.E2AP-v03.00",
            "serviceModelOID": cls.E2SM_RC_OID,
            "ranFunctionId": ran_func_id,
            "ricControlHeader": {
                "ricControlStyleType": 2,  # Radio Resource Allocation Control
                "controlActionId": 1,      # Slice-level PRB Quota & Link Adaptation
            },
            "ricControlMessage": {
                "rrmPolicyRatioList": slice_quotas,
                "totalScheduledPrbs": action.total_prbs,
            },
        }


class InRANE3CodeletAdapter:
    """Translator for O-RAN nGRG E3AP (RR-2024-10) / EdgeRIC `jbpf` Real-Time Codelet Deployment."""

    @staticmethod
    def build_e3_deploy_pdu(
        action: ControlAction, certified_tail_us: float, cb_threshold_us: float = 485.0
    ) -> Dict[str, Any]:
        src_bytes = (action.codelet_src or "").encode("utf-8")
        digest = hashlib.sha256(src_bytes).hexdigest()[:16]
        return {
            "protocol": "O-RAN.nGRG.E3AP-dApp-v1",
            "hookTarget": "DU_MAC_SCH_PRE_TTI",
            "codeletSha256": digest,
            "entrySymbol": "synthesize_control",
            "certifiedTailBoundUs": round(certified_tail_us, 2),
            "circuitBreakerTripUs": round(cb_threshold_us, 2),
            "timestampNs": time.time_ns(),
        }


class SCF5GFAPIAdapter:
    """Translator for Small Cell Forum (SCF 222.10.04) 5G FAPI P7 `UL_TTI.request` Slot Descriptors."""

    @staticmethod
    def build_ul_tti_request(
        sfn: int, slot: int, action: ControlAction, telemetry: RANTelemetry
    ) -> Dict[str, Any]:
        pdus: List[Dict[str, Any]] = []
        rb_start = 0
        for idx, (s_name, prbs) in enumerate(action.prb_alloc.items()):
            if prbs <= 0:
                continue
            s_info = telemetry.slices.get(s_name)
            eff_mcs = min(action.max_mcs, s_info.suggested_mcs if s_info else action.max_mcs)
            pdus.append(
                {
                    "pduType": "PUSCH_PDU",
                    "rnti": 0x1001 + idx,
                    "sNSSAI": s_name,
                    "bwpSize": telemetry.total_prbs,
                    "rbStart": rb_start,
                    "rbSize": prbs,
                    "mcsIndex": eff_mcs,
                    "mcsTable": "QAM256",
                    "nrOfLayers": 4,
                    "harqProcessId": slot % 8,
                }
            )
            rb_start += prbs

        return {
            "protocol": "SCF-5G-FAPI-222.10.04-P7",
            "msgId": "UL_TTI.request",
            "sfn": sfn % 1024,
            "slot": slot % 20,  # mu=1 (30 kHz SCS): 20 slots per 10 ms radio frame (0.5 ms TTI)
            "nPdus": len(pdus),
            "pdus": pdus,
        }


class CUDAMPSComputeAdapter:
    """Translator for AI-RAN Alliance Shared-GPU Orchestration via `nvidia-cuda-mps-control` IPC."""

    @staticmethod
    def format_mps_ipc_commands(
        action: ControlAction, l1_server_pid: int | None = None, ai_server_pid: int | None = None
    ) -> Dict[str, Any]:
        pct_l1 = max(10, min(95, int(round(action.alpha_l1 * 100))))
        pct_ai = max(10, 100 - pct_l1)
        cmds: List[str] = []
        if l1_server_pid is not None:
            cmds.append(f"set_active_thread_percentage {l1_server_pid} {pct_l1}")
        else:
            cmds.append(f"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE={pct_l1}  # 5G NR L1 Worker")
        if ai_server_pid is not None:
            cmds.append(f"set_active_thread_percentage {ai_server_pid} {pct_ai}")
        else:
            cmds.append(f"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE={pct_ai}  # Co-located Edge LLM Worker")
        return {
            "protocol": "NVIDIA-CUDA-MPS-Control-IPC",
            "l1SmPercentage": pct_l1,
            "aiSmPercentage": pct_ai,
            "controlCommands": cmds,
        }
