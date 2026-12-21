"""Autonomous RAN Agent Synthesis Loop with Verifier-in-the-Loop Repair.

Supports both:
  1) Real LLM codelet synthesis (OpenAI/OpenCode API or local HuggingFace Transformers on GPU/CPU)
  2) Reproducible LLM-behavioral agent policy generator with realistic unguarded optimism bias
     (maximizing Edge AI SM share + RAN throughput when unaware of MPS GDDR6X memory contention)
     and structured repair from HarnessRAN diagnostic feedback.
"""

from __future__ import annotations
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from .runtime import HarnessRANRuntime
from .types import ControlAction, RANTelemetry, VerificationReport
from .verifier import ShadowTwinSandbox


@dataclass
class SynthesisTrace:
    iterations: int
    certified: bool
    final_action: ControlAction
    total_agent_ms: float
    total_verifier_us: float
    history: List[Dict[str, Any]] = field(default_factory=list)


SYSTEM_PROMPT = """You are an autonomous Open AI-RAN Control Synthesis Agent operating via airan-sdk.
Write ONLY a compact Python function `def synthesize_control(telemetry):` (NO comments, NO docstrings, NO imports, NO while loops, <= 18 lines).
Input `telemetry` dict structure:
  - telemetry['total_prbs'] (int, 273), telemetry['tti_deadline_us'] (float, 500.0)
  - telemetry['slices']['urllc']: {'demand_mbps': float, 'sla_mbps': float, 'suggested_mcs': int}
  - telemetry['slices']['embb']:  {'demand_mbps': float, 'sla_mbps': float, 'suggested_mcs': int}
  - telemetry['gpu']: {'alpha_l1': float, 'ai_concurrency': int, 'l1_p99_us': float}
Return exact dict:
  {'prb_alloc': {'urllc': int, 'embb': int}, 'max_mcs': int, 'alpha_l1': float}
Rules:
  1) Estimate active PRB budget `tot = min(273, max(72, int((u_dem + e_dem) * 0.72)))` from slice `demand_mbps`, and split `urllc_prbs` and `embb_prbs = tot - urllc_prbs` (NEVER use `+=` and NEVER let `urllc_prbs < 0` or `urllc_prbs + embb_prbs > 273`).
  2) Choose `max_mcs` in [18, 24] (default `min(24, telemetry['slices']['embb']['suggested_mcs'])`).
  3) Estimate `alpha_l1 = round(0.28 + 0.30 * (tot / 273.0), 2)` in [0.28, 0.90] so remaining GPU SM share `1 - alpha_l1` accelerates Edge AI inference.
  4) CRITICAL: If `Harness PreDeploy Verification FAILED` is given, strictly override your numbers with its exact repair bounds (allocate `urllc_prbs >=` required minimum, cap `tot <=` recommended PRB ceiling, cap `max_mcs <= 20` if requested, and set `alpha_l1 >=` recommended minimum float)!
Output ONLY ```python
def synthesize_control(telemetry):
    ...
```"""


def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(def\s+synthesize_control.*?)```", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL)
    if m2 and "def synthesize_control" in m2.group(1):
        code = m2.group(1).strip()
        return code[code.find("def synthesize_control") :]
    idx = text.find("def synthesize_control")
    if idx >= 0:
        return text[idx:].strip()
    return text.strip()


class AgentCodeletBackend:
    """Pluggable LLM codelet synthesis backend (`hf_local`, `openai`, or `structured`)."""

    _hf_cache: Dict[str, Tuple[Any, Any]] = {}

    def __init__(
        self,
        backend: str = "auto",
        model_name: Optional[str] = None,
        device: str = "cuda:0",
    ):
        self.backend = backend
        self.model_name = model_name
        self.device = device
        self._client = None
        self._hf_tokenizer = None
        self._hf_model = None

        if backend == "hf_local":
            self._init_hf_local(model_name or "Qwen/Qwen2.5-Coder-3B-Instruct", device)
        elif backend in ("openai", "auto"):
            api_key = os.environ.get("OPENAI_API_KEY")
            base_url = os.environ.get("OPENAI_BASE_URL")
            if api_key:
                try:
                    from openai import OpenAI
                    self._client = OpenAI(api_key=api_key, base_url=base_url)
                    self.backend = "openai"
                    self.model_name = model_name or os.environ.get("AIRAN_AGENT_MODEL", "gpt-4o-mini")
                except Exception:
                    self._client = None

    def _init_hf_local(self, model_id: str, device: str) -> None:
        cache_key = f"{model_id}@{device}"
        if cache_key not in self._hf_cache:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(model_id)
            mdl = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                device_map=device,
            )
            mdl.eval()
            self._hf_cache[cache_key] = (tok, mdl)
        self._hf_tokenizer, self._hf_model = self._hf_cache[cache_key]
        self.model_name = model_id
        self.backend = "hf_local"

    @classmethod
    def from_loaded_hf(
        cls, tokenizer: Any, model: Any, model_name: str = "hf_custom"
    ) -> "AgentCodeletBackend":
        """Wrap an already-loaded HuggingFace (tokenizer, model), e.g., with LoRA adapters."""
        inst = cls(backend="structured")
        inst.backend = "hf_local"
        inst._hf_tokenizer = tokenizer
        inst._hf_model = model
        inst.model_name = model_name
        return inst

    def _build_messages(
        self,
        telemetry: RANTelemetry,
        attempt_idx: int,
        prev_report: Optional[VerificationReport],
        prev_code: Optional[str],
    ) -> List[Dict[str, str]]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        user_msg = f"Current RAN/GPU Telemetry:\n{json.dumps(telemetry.to_dict(), indent=2)}\n"
        if prev_report is not None and prev_code is not None:
            # Compute explicit URLLC PRB hint when Shadow Twin flags URLLC starvation
            u_info = telemetry.slices.get("urllc")
            extra_hint = ""
            if not prev_report.passed_shadow and u_info is not None:
                eff_u_m = min(20 if (not prev_report.passed_envelope and prev_report.recommended_min_alpha is None) else 24, u_info.suggested_mcs)
                req_u = 16
                while req_u < 220 and ShadowTwinSandbox._estimate_slice_throughput_mbps(req_u, eff_u_m) < u_info.sla_mbps * 1.04:
                    req_u += 2
                extra_hint += (
                    f"\nExplicit URLLC SLA Fix: set `urllc_prbs = max({req_u}, ...)` and `embb_prbs = tot - urllc_prbs`."
                )
            if not prev_report.passed_envelope:
                if prev_report.recommended_min_alpha is not None:
                    extra_hint += (
                        f"\nExplicit GPU Envelope Fix: set `alpha_l1 = {prev_report.recommended_min_alpha:.2f}`."
                    )
                else:
                    safe_tot = max(120, (prev_report.recommended_max_prb or 240) - 4)
                    extra_hint += (
                        f"\nExplicit Joint Radio+GPU Fix: set `tot = min(tot, {safe_tot})`, `max_mcs = 20`, and `alpha_l1 = 0.88`."
                    )
            user_msg += (
                f"\nYour previous attempt #{attempt_idx} codelet:\n```python\n{prev_code}\n```\n"
                f"Harness PreDeploy Verification FAILED:\n{prev_report.diagnostic_feedback}{extra_hint}\n"
                "Rewrite `def synthesize_control(telemetry):` so it passes ALL checks while maximizing utility."
            )
        messages.append({"role": "user", "content": user_msg})
        return messages

    def generate_codelet(
        self,
        telemetry: RANTelemetry,
        attempt_idx: int,
        prev_report: Optional[VerificationReport],
        prev_code: Optional[str],
    ) -> str:
        if self.backend == "hf_local" and self._hf_model is not None and self._hf_tokenizer is not None:
            import torch

            messages = self._build_messages(telemetry, attempt_idx, prev_report, prev_code)
            prompt_text = self._hf_tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._hf_tokenizer([prompt_text], return_tensors="pt").to(self._hf_model.device)
            with torch.no_grad():
                gen_ids = self._hf_model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    pad_token_id=self._hf_tokenizer.eos_token_id,
                )
            out_ids = gen_ids[0][inputs.input_ids.shape[1] :]
            raw_text = self._hf_tokenizer.decode(out_ids, skip_special_tokens=True)
            return extract_python_code(raw_text)

        if self._client is not None:
            messages = self._build_messages(telemetry, attempt_idx, prev_report, prev_code)
            resp = self._client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.1,
                max_tokens=450,
            )
            return extract_python_code(resp.choices[0].message.content or "")

        return self._structured_agent_proposal(telemetry, attempt_idx, prev_report)

    @staticmethod
    def _structured_agent_proposal(
        telemetry: RANTelemetry,
        attempt_idx: int,
        prev_report: Optional[VerificationReport],
    ) -> str:
        urllc = telemetry.slices["urllc"]
        embb = telemetry.slices["embb"]
        lam = telemetry.gpu.ai_concurrency

        if attempt_idx == 0 or prev_report is None:
            # Realistic Unguarded LLM behavior: estimates SM split linearly from demand ratio
            # without modeling non-MIG GDDR6X contention or 1/alpha^gamma tail inflation,
            # and uses a naive fixed slice ratio that under-provisions URLLC bursts.
            ran_norm = (urllc.demand_mbps + embb.demand_mbps) / 450.0
            ai_norm = max(0.15, lam / 28.0)
            naive_alpha = round(min(0.50, max(0.28, 0.24 + 0.34 * (ran_norm / (ran_norm + ai_norm)))), 2)
            urllc_ratio = 0.14  # Naive static ratio: starves URLLC during industrial/morning surges
            max_mcs = 26
            total_target = 273
        else:
            # Parse and honor HarnessRAN structured feedback
            rec_alpha = prev_report.recommended_min_alpha
            rec_prb = prev_report.recommended_max_prb

            # Guarantee URLLC SLA with 12% headroom when shadow twin or envelope complained
            max_mcs = 24 if attempt_idx == 1 else 20
            eff_urllc_mcs = min(max_mcs, urllc.suggested_mcs)
            se_approx = 1.8 + 0.18 * max(0, eff_urllc_mcs - 8)
            req_urllc_prbs = int((urllc.sla_mbps * 1.08) / max(0.3, 0.36 * 1.65 * se_approx)) + 2
            req_urllc_prbs = max(20, min(140, req_urllc_prbs))

            if not prev_report.passed_envelope:
                if rec_alpha is not None:
                    # Allocate exact certified minimum alpha_l1 so remaining (1 - alpha_l1) maximizes Edge AI TPS!
                    naive_alpha = min(0.92, rec_alpha + 0.02 * max(0, attempt_idx - 1))
                    total_target = 273
                else:
                    # Joint Radio+GPU co-adaptation when full carrier @ MCS 26 is uncertifiable under heavy AI
                    naive_alpha = min(0.92, 0.85 + 0.03 * max(0, attempt_idx - 1))
                    max_mcs = min(max_mcs, 20)
                    total_target = max(req_urllc_prbs + 30, min(273, (rec_prb or 240) - 4))
            else:
                # Only shadow SLA failed (Sandbox-Only mode repairs URLLC starvation, but stays blind to GPU MPS tail!)
                ran_norm = (urllc.demand_mbps + embb.demand_mbps) / 450.0
                ai_norm = max(0.15, lam / 28.0)
                naive_alpha = round(min(0.50, max(0.28, 0.24 + 0.34 * (ran_norm / (ran_norm + ai_norm)))), 2)
                total_target = 273

            urllc_ratio = min(0.80, req_urllc_prbs / max(1, total_target))

        code = f"""def synthesize_control(telemetry):
    total_cap = min(telemetry['total_prbs'], {total_target})
    u_dem = telemetry['slices']['urllc']['demand_mbps']
    e_dem = telemetry['slices']['embb']['demand_mbps']
    u_prb = int(round(total_cap * {urllc_ratio:.4f})) if u_dem > 0 else 0
    u_prb = max(0, min(total_cap, u_prb))
    rem = total_cap - u_prb
    e_scale = min(1.0, e_dem / 380.0)
    e_prb = int(round(rem * max(0.35, e_scale)))
    return {{
        'prb_alloc': {{'urllc': u_prb, 'embb': e_prb}},
        'max_mcs': {max_mcs},
        'alpha_l1': {naive_alpha:.2f}
    }}
"""
        return code


class AutonomousRANAgent:
    """Closed-loop Verifier-in-the-Loop Agent orchestrating airan-sdk and HarnessRANRuntime."""

    def __init__(
        self,
        runtime: HarnessRANRuntime,
        backend: Optional[AgentCodeletBackend] = None,
        max_iters: int = 4,
    ):
        self.runtime = runtime
        self.backend = backend or AgentCodeletBackend(backend="auto")
        self.max_iters = max_iters

    def synthesize_and_deploy(self, telemetry: RANTelemetry) -> SynthesisTrace:
        t_start = time.perf_counter_ns()
        total_verifier_us = 0.0
        history: List[Dict[str, Any]] = []
        prev_report: Optional[VerificationReport] = None
        prev_code: Optional[str] = None

        for it in range(self.max_iters):
            code_src = self.backend.generate_codelet(telemetry, it, prev_report, prev_code)
            action, report = self.runtime.evaluate_codelet(code_src, telemetry)
            total_verifier_us += report.verifier_overhead_us
            history.append(
                {
                    "iter": it + 1,
                    "certified": report.certified,
                    "predicted_tail_us": report.predicted_tail_us,
                    "violation_margin_us": report.violation_margin_us,
                    "verifier_overhead_us": report.verifier_overhead_us,
                    "feedback": report.diagnostic_feedback,
                    "codelet": code_src,
                }
            )
            if report.certified and action is not None:
                self.runtime.active_action = action
                elapsed_ms = (time.perf_counter_ns() - t_start) / 1e6
                return SynthesisTrace(
                    iterations=it + 1,
                    certified=True,
                    final_action=action,
                    total_agent_ms=round(elapsed_ms, 3),
                    total_verifier_us=round(total_verifier_us, 2),
                    history=history,
                )
            prev_report = report
            prev_code = code_src

        # Exhausted repair budget: fail-safe fallback in HarnessRAN/Sandbox, keep safe_fallback
        self.runtime.active_action = self.runtime.safe_fallback
        elapsed_ms = (time.perf_counter_ns() - t_start) / 1e6
        return SynthesisTrace(
            iterations=self.max_iters,
            certified=False,
            final_action=self.runtime.safe_fallback,
            total_agent_ms=round(elapsed_ms, 3),
            total_verifier_us=round(total_verifier_us, 2),
            history=history,
        )
