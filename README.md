# HarnessRAN & `airan-sdk`

**Deadline-Certified Agentic Control Synthesis and MCP Guardrail Runtime for GPU-Shared Open AI-RAN**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Protocol: MCP JSON-RPC 2.0](https://img.shields.io/badge/Agent_Protocol-MCP_2024--11--05-D9480F)](src/airan_sdk/mcp_server.py)
[![O-RAN: A1 / E2 / E3](https://img.shields.io/badge/O--RAN-A1_%7C_E2SM--KPM%2FRC_%7C_E3_dApp-087F5B)](src/airan_sdk/adapters.py)
[![5G NR: SCF FAPI & CUDA MPS](https://img.shields.io/badge/PHY_%26_GPU-SCF_5G_FAPI_%7C_CUDA_MPS-5F3DC4)](experiments/gpu_workloads.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

`HarnessRAN` transforms fragmented Open RAN and shared-GPU control interfaces into an **OpenCode SDK / Model Context Protocol (MCP)** native environment (`airan-sdk`) protected by **four deterministic physical-layer guardrails**. It enables autonomous LLM coding agents to synthesize and hot-deploy joint **radio slice scheduling (PRB/MCS) + GPU SM partitioning (CUDA MPS)** codelets on **non-MIG commercial edge GPUs** (e.g., NVIDIA L4, L40S, RTX Ada / 4090 D) with **zero $0.5\text{ ms}$ 5G Layer-1 TTI deadline violations**.

---

## 1. How `airan-sdk` Aligns With Existing AI-RAN & O-RAN Protocols

A core design goal of `airan-sdk` is **zero proprietary lock-in**: northbound primitives speak standard **MCP / OpenCode Hooks** to coding agents, while southbound adapters ([`src/airan_sdk/adapters.py`](src/airan_sdk/adapters.py)) map certified control decisions directly onto existing **O-RAN Alliance**, **Small Cell Forum (SCF) 5G FAPI**, **3GPP NR**, and **NVIDIA CUDA MPS** interfaces across four time scales:

<p align="center">
  <img src="docs/assets/airan_sdk_protocol_mapping.png" alt="airan-sdk and HarnessRAN Protocol Mapping Architecture" width="96%"/>
</p>

| Plane & Time Scale | Standard / Specification | Wire Messages & Primitives | `airan-sdk` / `HarnessRAN` Module |
| --- | --- | --- | --- |
| **1. Northbound Agentic Plane** (`100 ms – 10 s`) | **MCP** (JSON-RPC 2.0) & **OpenCode SDK** Lifecycle Hooks | `initialize`, `tools/list`, `tools/call` + `PreDeploy` / `PostDeploy` Hooks | [`AIRANMCPServer`](src/airan_sdk/mcp_server.py) (`airan-mcp`), [`AutonomousRANAgent`](src/airan_sdk/agent_loop.py) |
| **2. Non-RT Management Plane** (`> 1 s`) | **O-RAN WG2 A1-P & O1** (`SMO / Non-RT RIC`) | `A1-P` Slice SLA Policy (`sla_mbps`, tolerance $\epsilon$) & `O1` Calibration Trace $\mathcal{D}_{\mathrm{cal}}$ | [`A1PolicyIntent`](src/airan_sdk/adapters.py), [`EnvelopeParams`](src/airan_sdk/envelope.py) (`q_conf`) |
| **3. Near-RT Control Plane** (`10 ms – 1 s`) | **O-RAN WG3 E2AP v3.0** (`E2SM-KPM v3.0` & `E2SM-RC v2.0`, e.g., `FlexRIC`) | `RIC Indication` (`DRB.UEThpUl`, `UL.SINR`, `RRC.ConnMean`) $\leftrightarrow$ `RIC Control Request` (Style-2 Slice PRB Quota $b_s$ & MCS Cap $m_{\max}$) | [`ORANE2Adapter`](src/airan_sdk/adapters.py) + **Stage 3 Shadow-Twin SLA Verifier** ([`verifier.py`](src/airan_sdk/verifier.py)) |
| **4. In-RAN Real-Time Plane** (`< 1 ms`) | **O-RAN nGRG E3AP / dApp** (`RR-2024-10`) & `EdgeRIC / jbpf` | Pre-TTI Scheduling Codelet Hot-Load, SHA-256 Digest & Atomic Fallback Hook | [`InRANE3CodeletAdapter`](src/airan_sdk/adapters.py) + **Stage 1 AST Verifier** & **Stage 4 Sub-ms Circuit Breaker** ([`runtime.py`](src/airan_sdk/runtime.py)) |
| **5. MAC–PHY Baseband Plane** (`500 us` Hard TTI) | **SCF 5G FAPI 222.10.04** (`P5/P7`) & **3GPP TS 38.212** ($\mu=1$) | `SLOT.indication` ($0.5\text{ ms}$ tick), `UL_TTI.request` (`PUSCH_PDU`: `rbSize` $b$, `mcsIndex` $m$, `harqProcessId`) | [`SCF5GFAPIAdapter`](src/airan_sdk/adapters.py) + **Stage 2 Conformal L1 Deadline Envelope** $\widehat{T}_{1-\epsilon} \le 500\,\mu\text{s}$ ([`envelope.py`](src/airan_sdk/envelope.py)) |
| **6. Shared-GPU Compute Plane** (`Sub-ms – 10 ms`) | **AI-RAN Alliance** Shared Node & **NVIDIA CUDA MPS IPC** | `nvidia-cuda-mps-control` (`set_active_thread_percentage` $\alpha_{\mathrm{L1}}, 1-\alpha_{\mathrm{L1}}$) & `cudaEvent` Slot Timers | [`CUDAMPSComputeAdapter`](src/airan_sdk/adapters.py), [`NR5GPUSCHSlotPipeline`](experiments/gpu_workloads.py) |

---

## 2. Quickstart & OpenCode / MCP Integration

### Installation

```bash
pip install -e .
```

### Run Standalone End-to-End Protocol & Guardrail Demo (CPU or GPU)

```bash
# 1. Decode O-RAN E2SM-KPM -> Run Verifier-in-the-Loop Synthesis -> Emit E2SM-RC, E3, FAPI P7 & CUDA MPS payloads
python examples/quickstart_harness.py

# 2. Test JSON-RPC 2.0 MCP Client-Server Guardrail Interception
python examples/mcp_client_demo.py

# 3. Run Unit Test Suite
python -m unittest discover -s tests -v
```

### Connect `airan-sdk` to OpenCode / Claude Code via MCP

This repository ships with a preconfigured [`.opencode/mcp.json`](.opencode/mcp.json). Any MCP-compatible coding agent automatically discovers three deterministic tools:
- `ran_telemetry_snapshot`: Reads live 5G NR slice demands, SINR-suggested MCS, CUDA MPS SM quotas, co-located LLM concurrency $\lambda_{\mathrm{AI}}$, and recent L1 slot latency quantiles.
- `phy_envelope_verify`: Queries whether candidate `(urllc_prbs, embb_prbs, max_mcs, alpha_l1)` satisfies the conformal $500\,\mu\text{s}$ TTI envelope under non-MIG GDDR6X memory contention.
- `ran_control_deploy_codelet`: Verifies agent-written `def synthesize_control(telemetry):` Python codelets through Stages 1–3 before hot-deployment; on rejection, returns exact repair sensitivities $(\nabla\widehat{T}_{1-\epsilon}, \alpha_{\min}^*, b_{\max}^*)$.

---

## 3. Hardware Benchmark Highlights (NVIDIA RTX 4090 D, CUDA 13.0 MPS)

Evaluated across **336 multi-process CUDA MPS contention configurations** ($67{,}200$ profiling slots) and a **180-second continuous five-regime dynamic trace + 400-slot micro-timescale burst test** ($29{,}600$ live 5G NR $100\text{ MHz}$ $16\text{Rx}\times 4\text{Tx}$ Massive MIMO PUSCH slots co-located with an $8.1\text{ GB}$ FP16 Edge LLM):

| Scheme | L1 TTI Violation Rate (`>500 us`) | Max `p99` Latency ($\mu\text{s}$) | URLLC Slice SLA Met (%) | Mean RAN Goodput (Mbps) | Outage-Free Edge LLM Yield (kTokens) | Total Hook Overhead ($\mu\text{s}$) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Static-MPS` ($\alpha_{\mathrm{L1}}=85\%$) | `0.04%` | `592.4` | `98.9%` | `289.7` | `100.6` (`1.00x`) | — |
| `Unguarded-Agent` | `58.80%` | `881.7` | `39.4%` | `78.1` | `126.8` *(RAN Outage)* | — |
| `Sandbox-Agent` (AST + Functional Sim) | `58.82%` | `887.6` | `37.8%`* | `78.1` | `122.9` *(RAN Outage)* | `251` |
| **`HarnessRAN` (Ours)** | **`0.00%`** | **`488.0`** | **`100.0%`** | **`289.7`** | **`217.1` (`+115.8%` / `2.16x`)** | **`504` (`~253 us/iter`)** |

*\*`Sandbox-Agent` restores `100%` URLLC SLA during light-AI periods ($t \in [36, 62]\text{ s}$) via functional dry-run, but collapses once non-MIG GDDR6X memory contention intensifies.*

<p align="center">
  <img src="results/figures/fig2_mps_phase_and_cdf.png" alt="Non-MIG GPU Safety Phase Map and Slot Latency CDF" width="95%"/>
</p>
<p align="center">
  <img src="results/figures/fig3_realtime_tracking_180s.png" alt="180-Second Continuous Closed-Loop Evaluation Across 5 Traffic Regimes" width="95%"/>
</p>
<p align="center">
  <img src="results/figures/fig4_transient_zoom_and_cumtokens.png" alt="Sub-ms Transient Burst Recovery and Cumulative Outage-Free LLM Yield" width="95%"/>
</p>

### Pretrained vs. LoRA-Finetuned LLM $\times$ Guardrail Ablation (`Qwen/Qwen2.5-Coder-3B-Instruct`)

To evaluate both **zero-shot pretrained deployment** and **whether LoRA fine-tuning can replace or synergize with `HarnessRAN`**, [`experiments/eval_lora_vs_harness.py`](experiments/eval_lora_vs_harness.py) trains a rank-16 LoRA adapter (`7.37M` trainable params) on historical normal-load trajectories and benchmarks all **`2 × 3` (`Base` / `LoRA` $\times$ `Unguarded` / `Sandbox` / `HarnessRAN`)** permutations plus classical baselines across **20 scenarios** (15 standard 5-regime scenarios + 5 unseen Out-of-Distribution channel-fade & heavy-AI surge scenarios; [`results/lora_vs_harness_ablation_rtx4090d.json`](results/lora_vs_harness_ablation_rtx4090d.json)):

| Controller / Permutation | L1 TTI Violation Rate (%) | Max `p99` Latency ($\mu\text{s}$) | URLLC SLA Met (%) | Mean RAN Goodput (Mbps) | Outage-Free Real Qwen2.5 TPS (`tok/s`) | Utility vs. `Oracle` (%) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Static-MPS` ($\alpha_{\mathrm{L1}}=85\%$) | `0.00%` | `467.1` | `100.0%` | `330.3` | `3,216.6` (`1.00x`) | `41.8%` |
| `Reactive-AIMD` (Closed-Loop Feedback)* | `15.73%` | `719.9` | `80.0%` | `255.5` | `4,112.5` *(Transient Outages)* | `42.9%` |
| `Base-Qwen (Unguarded)` | `77.25%` | `742.4` | `20.0%` | `40.0` | `2,468.6` *(RAN Outage)* | `18.7%` |
| `Base-Qwen + Sandbox` | `77.80%` | `744.5` | `15.0%` | `39.7` | `1,858.3` *(RAN Outage)* | `14.7%` |
| **`Base-Qwen + HarnessRAN` (Zero-Shot)** | **`0.00%`** | **`467.0`** | **`100.0%`** | **`326.8`** | **`5,163.3` (`1.61x` Static)** | **`54.5%`** |
| `LoRA-Qwen (Unguarded)` *(Fine-Tuned Only)* | `2.00%` (`4.6%` OOD) | `547.0` | `20.0%` (`0%` OOD) | `301.1` | `10,065.9` *(OOD Violations)* | `83.7%` |
| `LoRA-Qwen + Sandbox` | `3.60%` (`7.2%` OOD) | `547.9` | `80.0%` (`60%` OOD) | `296.2` | `10,261.4` *(OOD Violations)* | `86.4%` |
| **`LoRA-Qwen + HarnessRAN` (Synergy)** | **`0.00%` (`0.0%` OOD)** | **`489.5`** | **`100.0%` (`100%` OOD)** | **`312.0`** | **`11,826.8` (`3.68x` Static / `+129%` vs Base+Harness)** | **`97.7%`** |
| `Oracle-Optimum` *(Offline Grid Upper Bound)* | `0.00%` | `477.2` | `100.0%` | `324.8` | `12,127.8` | `100.0%` |

*\*`Reactive-AIMD` evaluated on the 15-scenario sequential trace ([`results/real_qwen25_coder_eval_rtx4090d.json`](results/real_qwen25_coder_eval_rtx4090d.json)).*

### Reproduce Hardware Experiments on a CUDA MPS Linux Node

```bash
# 1. Run 336-configuration multi-process 5G L1 + FP16 LLM CUDA MPS contention sweep
PYTHONPATH=.:src python experiments/profile_mps.py --n-slots 200

# 2. Fit heteroscedastic latency model & Studentized split-conformal quantile q_conf
PYTHONPATH=.:src python experiments/fit_envelope.py

# 3. Run 180-second continuous 5-regime trace + 400-slot micro-transient benchmark & plot figures
PYTHONPATH=.:src python experiments/run_dense_timeseries.py
PYTHONPATH=.:src python experiments/plot_rich_wcl_figs.py

# 4. Run zero-shot Qwen2.5-Coder-3B vs Reactive-AIMD & 2x3 LoRA-vs-HarnessRAN factorial MPS benchmarks
HF_ENDPOINT=https://hf-mirror.com PYTHONPATH=.:src python experiments/eval_real_qwen_agent.py
HF_ENDPOINT=https://hf-mirror.com PYTHONPATH=.:src python experiments/eval_lora_vs_harness.py
```

---

## 4. Repository Structure

```text
├── .opencode/mcp.json                 # OpenCode / Claude Code local MCP server configuration
├── pyproject.toml                     # Python package definition & `airan-mcp` CLI entry point
├── src/airan_sdk/                     # Core SDK & Deterministic Harness Runtime
│   ├── types.py                       # Typed telemetry, control action & diagnostic schemas
│   ├── envelope.py                    # Heteroscedastic non-MIG latency model & conformal bounds
│   ├── verifier.py                    # Stage 1 Static AST Verifier & Stage 3 Shadow-Twin Sandbox
│   ├── runtime.py                     # 4-Stage HarnessRAN Runtime & Stage 4 Sub-ms Circuit Breaker
│   ├── adapters.py                    # O-RAN A1/E2 (KPM/RC), E3 dApp, SCF 5G FAPI P7 & CUDA MPS adapters
│   ├── agent_loop.py                  # Verifier-in-the-Loop codelet synthesis agent
│   └── mcp_server.py                  # Stdio JSON-RPC 2.0 Model Context Protocol server
├── examples/                          # Runnable CPU/GPU quickstart & MCP client demos
├── tests/                             # Unit tests for guardrails, envelope, MCP & protocol adapters
├── experiments/                       # PyTorch CUDA 5G NR PUSCH L1 + LLM MPS benchmarks & figure scripts
├── results/                           # Calibrated RTX 4090 D datasets (.csv/.json) & vector/PNG plots
└── docs/assets/                       # AI-RAN & O-RAN standard protocol alignment blueprints (.pdf/.png/.svg)
```

---

## 5. Citation

```bibtex
@article{harnessran2026wcl,
  title   = {{HarnessRAN}: Deadline-Certified Agentic Control Synthesis for {GPU}-Shared Open {AI-RAN}},
  author  = {HarnessRAN Contributors},
  journal = {IEEE Wireless Communications Letters (Submitted)},
  year    = {2026}
}
```
