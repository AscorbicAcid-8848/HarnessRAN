"""Multi-Process CUDA MPS Contention Profiler on Non-MIG Edge GPU (RTX 4090 D).

Spawns two isolated OS processes attached to a dedicated user-space `nvidia-cuda-mps-control`
daemon with explicit `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` partitions:
  - Worker A (Co-located Edge AI LLM Engine): partition `alpha_ai = max(10%, 100% - alpha_l1)`
  - Worker B (5G NR 100MHz Massive MIMO PUSCH L1 Pipeline): partition `alpha_l1`

Measures real microsecond-level 5G L1 slot execution latency distributions (mean, std, p50,
p95, p99, max, 500us TTI violation rate) alongside concurrent Edge AI throughput (Tokens/s).
"""

from __future__ import annotations
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


MPS_PIPE_DIR = "/tmp/airan_mps_pipe_zzh"
MPS_LOG_DIR = "/tmp/airan_mps_log_zzh"


def start_mps_daemon() -> bool:
    """Start user-space CUDA MPS control daemon cleanly."""
    stop_mps_daemon()
    Path(MPS_PIPE_DIR).mkdir(parents=True, exist_ok=True)
    Path(MPS_LOG_DIR).mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_MPS_PIPE_DIRECTORY"] = MPS_PIPE_DIR
    env["CUDA_MPS_LOG_DIRECTORY"] = MPS_LOG_DIR
    env["CUDA_VISIBLE_DEVICES"] = "0"
    try:
        res = subprocess.run(
            ["nvidia-cuda-mps-control", "-d"],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        time.sleep(0.4)
        return res.returncode == 0
    except Exception as exc:
        print(f"[WARN] Could not launch MPS daemon: {exc}", file=sys.stderr)
        return False


def stop_mps_daemon() -> None:
    env = os.environ.copy()
    env["CUDA_MPS_PIPE_DIRECTORY"] = MPS_PIPE_DIR
    env["CUDA_MPS_LOG_DIRECTORY"] = MPS_LOG_DIR
    try:
        subprocess.run(
            ["nvidia-cuda-mps-control"],
            input="quit\n",
            env=env,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        pass
    shutil.rmtree(MPS_PIPE_DIR, ignore_errors=True)
    shutil.rmtree(MPS_LOG_DIR, ignore_errors=True)


def run_ai_worker_loop(stop_file: str, stats_file: str, batch_size: int) -> None:
    """Subprocess entry point: continuously runs FP16 Edge LLM under assigned MPS SM quota."""
    import torch
    from experiments.gpu_workloads import ColocatedEdgeLLMEngine

    engine = ColocatedEdgeLLMEngine(device="cuda:0")
    # Warmup
    for _ in range(6):
        engine.step_batch(max(1, batch_size))

    # Signal ready by writing initial stats file
    Path(stats_file).write_text(json.dumps({"ready": True, "tps": 0.0}), encoding="utf-8")

    total_tokens = 0
    total_ms = 0.0
    steps = 0
    while not Path(stop_file).exists():
        toks, dt_ms = engine.step_batch(batch_size)
        if batch_size > 0 and steps >= 2:
            total_tokens += toks
            total_ms += dt_ms
        steps += 1

    tps = (total_tokens / (total_ms / 1e3)) if total_ms > 0 else 0.0
    Path(stats_file).write_text(
        json.dumps(
            {
                "ready": True,
                "steps": steps,
                "total_tokens": total_tokens,
                "total_ms": round(total_ms, 2),
                "tps": round(tps, 2),
            }
        ),
        encoding="utf-8",
    )


def run_l1_worker_sweep(configs_json: str, out_json: str, n_slots: int) -> None:
    """Subprocess entry point: runs 5G NR 100MHz PUSCH L1 slots under assigned MPS SM quota."""
    import torch
    from experiments.gpu_workloads import NR5GPUSCHSlotPipeline

    configs = json.loads(Path(configs_json).read_text(encoding="utf-8"))
    pipe = NR5GPUSCHSlotPipeline(device="cuda:0")
    pipe.warmup(n_iters=48)

    records: List[Dict[str, Any]] = []
    for cfg in configs:
        prbs = int(cfg["prbs"])
        mcs = int(cfg["mcs"])
        # Per-config micro-warmup
        for _ in range(12):
            pipe.run_slot(prbs, mcs)

        latencies = np.empty(n_slots, dtype=np.float64)
        for i in range(n_slots):
            latencies[i] = pipe.run_slot(prbs, mcs)

        records.append(
            {
                "prbs": prbs,
                "mcs": mcs,
                "n_slots": n_slots,
                "mean_us": round(float(np.mean(latencies)), 2),
                "std_us": round(float(np.std(latencies)), 2),
                "p50_us": round(float(np.percentile(latencies, 50)), 2),
                "p95_us": round(float(np.percentile(latencies, 95)), 2),
                "p99_us": round(float(np.percentile(latencies, 99)), 2),
                "p995_us": round(float(np.percentile(latencies, 99.5)), 2),
                "max_us": round(float(np.max(latencies)), 2),
                "viol_rate_500us": round(float(np.mean(latencies > 500.0)), 5),
                "raw_quantiles_us": [
                    round(float(x), 2)
                    for x in np.percentile(latencies, [10, 25, 50, 75, 90, 95, 98, 99, 99.5, 100])
                ],
            }
        )

    Path(out_json).write_text(json.dumps(records, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["ai", "l1"], default=None)
    parser.add_argument("--stop-file", type=str, default="")
    parser.add_argument("--stats-file", type=str, default="")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--configs-json", type=str, default="")
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--n-slots", type=int, default=250)
    args = parser.parse_args()

    if args.worker == "ai":
        run_ai_worker_loop(args.stop_file, args.stats_file, args.batch_size)
        return
    if args.worker == "l1":
        run_l1_worker_sweep(args.configs_json, args.out_json, args.n_slots)
        return

    # Orchestrator mode
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/tmp/airan_prof_work")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    mps_ok = start_mps_daemon()
    print(f"[INFO] CUDA MPS daemon started: {mps_ok}")

    alphas = [0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 0.95]
    ai_loads = [0, 4, 16, 32]
    prb_grid = [68, 136, 204, 273]
    mcs_grid = [8, 16, 24]

    l1_configs = [{"prbs": b, "mcs": m} for b in prb_grid for m in mcs_grid]
    cfg_path = tmp_dir / "l1_configs.json"
    cfg_path.write_text(json.dumps(l1_configs), encoding="utf-8")

    all_rows: List[Dict[str, Any]] = []
    t_global = time.time()

    try:
        for alpha_l1 in alphas:
            pct_l1 = int(round(alpha_l1 * 100))
            pct_ai = max(10, 100 - pct_l1)

            for ai_batch in ai_loads:
                stop_file = tmp_dir / "stop_ai.flag"
                stats_file = tmp_dir / "ai_stats.json"
                l1_out = tmp_dir / "l1_out.json"
                for p in (stop_file, stats_file, l1_out):
                    if p.exists():
                        p.unlink()

                ai_proc = None
                if ai_batch > 0:
                    env_ai = os.environ.copy()
                    if mps_ok:
                        env_ai["CUDA_MPS_PIPE_DIRECTORY"] = MPS_PIPE_DIR
                        env_ai["CUDA_MPS_LOG_DIRECTORY"] = MPS_LOG_DIR
                        env_ai["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(pct_ai)
                    ai_proc = subprocess.Popen(
                        [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            "--worker",
                            "ai",
                            "--stop-file",
                            str(stop_file),
                            "--stats-file",
                            str(stats_file),
                            "--batch-size",
                            str(ai_batch),
                        ],
                        env=env_ai,
                    )
                    # Wait for AI worker warmup & persistent GDDR6X load
                    t_wait = time.time()
                    while not stats_file.exists() and (time.time() - t_wait) < 30.0:
                        time.sleep(0.1)
                    time.sleep(0.15)

                env_l1 = os.environ.copy()
                if mps_ok:
                    env_l1["CUDA_MPS_PIPE_DIRECTORY"] = MPS_PIPE_DIR
                    env_l1["CUDA_MPS_LOG_DIRECTORY"] = MPS_LOG_DIR
                    env_l1["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(pct_l1)

                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--worker",
                        "l1",
                        "--configs-json",
                        str(cfg_path),
                        "--out-json",
                        str(l1_out),
                        "--n-slots",
                        str(args.n_slots),
                    ],
                    env=env_l1,
                    check=True,
                )

                ai_tps = 0.0
                if ai_proc is not None:
                    stop_file.write_text("1", encoding="utf-8")
                    ai_proc.wait(timeout=15)
                    if stats_file.exists():
                        ai_tps = float(
                            json.loads(stats_file.read_text(encoding="utf-8")).get("tps", 0.0)
                        )

                l1_records = json.loads(l1_out.read_text(encoding="utf-8"))
                for rec in l1_records:
                    row = {
                        "alpha_l1": alpha_l1,
                        "pct_l1": pct_l1,
                        "pct_ai": pct_ai if ai_batch > 0 else 0,
                        "ai_concurrency": ai_batch,
                        "ai_tps": ai_tps,
                        **rec,
                    }
                    all_rows.append(row)

                sample_273 = [r for r in l1_records if r["prbs"] == 273 and r["mcs"] == 24][0]
                print(
                    f"[PROFILE] alpha_L1={alpha_l1:.2f} | AI_batch={ai_batch:2d} (TPS={ai_tps:7.1f}) "
                    f"| L1@273PRB,MCS24: mean={sample_273['mean_us']:6.1f}us, "
                    f"p99={sample_273['p99_us']:6.1f}us, viol={sample_273['viol_rate_500us']*100:5.1f}%"
                )
    finally:
        stop_mps_daemon()

    json_path = results_dir / "mps_profiling_rtx4090d.json"
    csv_path = results_dir / "mps_profiling_rtx4090d.csv"
    payload = {
        "gpu": "NVIDIA GeForce RTX 4090 D",
        "mps_enabled": mps_ok,
        "tti_deadline_us": 500.0,
        "elapsed_sec": round(time.time() - t_global, 2),
        "n_configs": len(all_rows),
        "records": all_rows,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_fields = [
        "alpha_l1", "pct_l1", "pct_ai", "ai_concurrency", "ai_tps",
        "prbs", "mcs", "n_slots", "mean_us", "std_us",
        "p50_us", "p95_us", "p99_us", "p995_us", "max_us", "viol_rate_500us",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in all_rows:
            writer.writerow({k: r[k] for k in csv_fields})

    print(f"[DONE] Saved {len(all_rows)} profiling configurations to {json_path}")


if __name__ == "__main__":
    main()
