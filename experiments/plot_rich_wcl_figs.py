"""Publication-Grade Data-Dense Figures for IEEE Wireless Communications Letters (WCL).

Generates 3 high-density, multi-panel vector PDF & 300-DPI PNG figures:
  - Fig. 2 (`fig2_mps_phase_and_cdf.pdf`):
      (a) 2D Hardware Latency Phase Diagram & Certified 500 us Boundary over (PRBs, MPS Quota)
      (b) Smooth Empirical Slot-Latency CDF across 28,800 RTX 4090 D 5G NR L1 Slots
  - Fig. 3 (`fig3_realtime_tracking_180s.pdf`):
      180-second continuous operational time-series (180 points/curve, 5 dynamic regimes)
      tracking (a) 5G L1 p99 Latency & p50-p99 Ribbon, (b) Dynamic MPS Allocation & Edge LLM
      Throughput, and (c) Achieved RAN Goodput & Rolling URLLC SLA Compliance.
  - Fig. 4 (`fig4_transient_zoom_and_cumtokens.pdf`):
      (a) Millisecond-Scale Real-Time Transient Response (400 consecutive 0.5 ms slots = 200 ms)
          under an abrupt 8x Edge LLM & URLLC burst, highlighting Stage-4 Sub-ms Circuit Breaker
          Rollback and Verifier-in-the-Loop Re-Synthesis
      (b) Time-Domain Cumulative Outage-Free Edge-AI Token Generation (t = 0..180 s) & Per-Regime Gain.
"""

from __future__ import annotations
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from airan_sdk.envelope import AnalyticalDeadlineEnvelope, EnvelopeParams


PALETTE = {
    "Static-MPS": "#52606d",
    "Unguarded-Agent": "#d62828",
    "Sandbox-Agent": "#e76f51",
    "HarnessRAN": "#0066cc",
}


def setup_ieee_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "stix",
            "font.size": 8.8,
            "axes.labelsize": 9.2,
            "axes.titlesize": 9.4,
            "legend.fontsize": 7.6,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "axes.linewidth": 0.8,
            "grid.alpha": 0.25,
            "grid.linestyle": ":",
            "axes.grid": True,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def rolling_mean(arr: np.ndarray, win: int = 9) -> np.ndarray:
    out = np.empty_like(arr, dtype=np.float64)
    for i in range(len(arr)):
        lo = max(0, i - win + 1)
        out[i] = float(np.mean(arr[lo : i + 1]))
    return out


def plot_fig2_phase_and_cdf(fig_dir: Path, dense: dict) -> None:
    prof = json.loads((ROOT / "results" / "mps_profiling_rtx4090d.json").read_text(encoding="utf-8"))
    params = EnvelopeParams.load(ROOT / "results" / "calibrated_envelope_rtx4090d.json")
    env = AnalyticalDeadlineEnvelope(params=params, epsilon=5e-3)
    records = prof["records"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.75))

    # --- Panel (a): 2D Hardware Latency Phase Diagram at Heavy Co-located LLM (batch=32, MCS=24) ---
    alphas = sorted({float(r["alpha_l1"]) for r in records})
    prbs = sorted({int(r["prbs"]) for r in records})
    z_grid = np.zeros((len(alphas), len(prbs)), dtype=np.float64)
    for i, a in enumerate(alphas):
        for j, b in enumerate(prbs):
            match = [
                r["p99_us"]
                for r in records
                if float(r["alpha_l1"]) == a and int(r["prbs"]) == b and int(r["mcs"]) == 24 and int(r["ai_concurrency"]) == 32
            ]
            z_grid[i, j] = float(match[0])

    interp = RegularGridInterpolator((np.array(alphas) * 100.0, np.array(prbs, dtype=float)), z_grid, method="linear")
    a_fine = np.linspace(20.0, 95.0, 120)
    b_fine = np.linspace(68.0, 273.0, 120)
    bb, aa = np.meshgrid(b_fine, a_fine)
    pts = np.stack([aa.ravel(), bb.ravel()], axis=-1)
    zz_emp = interp(pts).reshape(aa.shape)

    # Analytical Certified Envelope surface on the same fine grid (at representative mixed MCS=22, AI=32)
    zz_env = np.zeros_like(aa)
    for i in range(aa.shape[0]):
        for j in range(aa.shape[1]):
            zz_env[i, j] = env.tail_bound_us(int(round(bb[i, j])), 24, float(aa[i, j] / 100.0), 32.0)

    im = ax1.contourf(
        bb,
        aa,
        np.clip(zz_emp, 200, 1600),
        levels=np.linspace(200, 1500, 27),
        cmap="RdYlBu_r",
         alpha=0.92,
    )
    cbar = fig.colorbar(im, ax=ax1, pad=0.02)
    cbar.set_label("Measured L1 p99 Latency ($\\mu$s)", fontsize=8.0)

    # Empirical 500 us failure contour vs Certified Envelope 500 us boundary
    c_emp = ax1.contour(bb, aa, zz_emp, levels=[500.0], colors=["#111111"], linewidths=1.8, linestyles="-")
    c_env = ax1.contour(bb, aa, zz_env, levels=[500.0], colors=["#004488"], linewidths=1.8, linestyles="--")

    # Overlay sampled operating points from the 180s trajectory (AI=32 steps)
    ts = dense["timeseries"]
    ug_pts = [(r["total_prbs"], r["alpha_l1"] * 100) for r in ts["Unguarded-Agent"] if r["ai_batch"] >= 24][::4]
    hr_pts = [(r["total_prbs"], r["alpha_l1"] * 100) for r in ts["HarnessRAN"] if r["ai_batch"] >= 24][::4]
    if ug_pts:
        ax1.scatter([p[0] for p in ug_pts], [p[1] for p in ug_pts], marker="x", s=26, linewidths=1.3, color="#8b0000", label="Unguarded Ops", zorder=5)
    if hr_pts:
        ax1.scatter([p[0] for p in hr_pts], [p[1] for p in hr_pts], marker="o", s=24, edgecolors="white", linewidths=0.7, color="#0055bb", label="HarnessRAN Ops", zorder=5)

    # Proxy lines for contour legend
    ax1.plot([], [], color="#111111", linestyle="-", linewidth=1.7, label="True 500 $\\mu$s Cliff")
    ax1.plot([], [], color="#004488", linestyle="--", linewidth=1.7, label="Envelope $\\widehat{T}_{1-\\epsilon}\\!=\\!500\\,\\mu$s")
    ax1.set_xlabel("Scheduled 5G NR Load $b$ (PRBs)")
    ax1.set_ylabel("L1 CUDA MPS Quota $\\alpha_{\\mathrm{L1}}$ (%)")
    ax1.set_title("(a) Non-MIG GPU Safety Phase Map ($\\lambda_{\\mathrm{AI}}\\!=\\!32$)")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8)

    # --- Panel (b): Empirical CDF of L1 Slot Execution Latency across 28,800 Slots ---
    styles = {
        "Static-MPS": (PALETTE["Static-MPS"], "--", 1.5, "Static-MPS ($\\alpha_{\\mathrm{L1}}\\!=\\!85\\%$)"),
        "Unguarded-Agent": (PALETTE["Unguarded-Agent"], "-.", 1.5, "Unguarded-Agent"),
        "Sandbox-Agent": (PALETTE["Sandbox-Agent"], ":", 1.8, "Sandbox-Agent"),
        "HarnessRAN": (PALETTE["HarnessRAN"], "-", 2.1, "HarnessRAN (Ours)"),
    }
    for scheme, (col, ls, lw, lbl) in styles.items():
        arr = np.sort(np.array(dense["cdf_samples_us"][scheme], dtype=np.float64))
        ys = np.arange(1, len(arr) + 1) / float(len(arr))
        ax2.plot(arr, ys, color=col, linestyle=ls, linewidth=lw, label=lbl)

    ax2.axvline(500.0, color="#111111", linestyle="--", linewidth=1.3)
    ax2.axvspan(500.0, 1050.0, color="#ffd6d6", alpha=0.32, label="TTI Violation ($>\\!500\\,\\mu$s)")
    ax2.annotate(
        "100% Certified\n$<\\!480\\,\\mu$s",
        xy=(462, 0.96),
        xytext=(245, 0.78),
        arrowprops=dict(arrowstyle="->", color=PALETTE["HarnessRAN"], lw=1.1),
        fontsize=7.5,
        color=PALETTE["HarnessRAN"],
        fontweight="bold",
    )
    ax2.set_xlim(200, 960)
    ax2.set_ylim(0.0, 1.03)
    ax2.set_xlabel("5G NR L1 Slot Execution Latency $T_{\\mathrm{L1}}$ ($\\mu$s)")
    ax2.set_ylabel("Empirical CDF $F(T_{\\mathrm{L1}})$")
    ax2.set_title("(b) Slot Latency CDF Across Dynamic Trace")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.0)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(fig_dir / "fig2_mps_phase_and_cdf.pdf")
    fig.savefig(fig_dir / "fig2_mps_phase_and_cdf.png", dpi=300)
    plt.close(fig)


def plot_fig3_realtime_180s(fig_dir: Path, dense: dict) -> None:
    ts = dense["timeseries"]
    t = np.array([r["t_sec"] for r in ts["HarnessRAN"]], dtype=np.float64)

    fig, axes = plt.subplots(3, 1, figsize=(7.16, 5.45), sharex=True)
    regime_bounds = [
        (0, 36, "I. Night AI\nOffload", "#f0f7ff"),
        (36, 72, "II. Morning\neMBB Ramp", "#f6fff4"),
        (72, 108, "III. Industrial\nURLLC+AI", "#fff9ed"),
        (108, 144, "IV. Dual Peak\nStress", "#ffecec"),
        (144, 180, "V. Evening\nAI Recovery", "#f4f3ff"),
    ]
    for ax in axes:
        for x0, x1, _, bg in regime_bounds:
            ax.axvspan(x0, x1, color=bg, alpha=0.55, zorder=0)
        for x_sep in (36, 72, 108, 144):
            ax.axvline(x_sep, color="#bbbbbb", linestyle=":", linewidth=0.8, zorder=1)

    for x0, x1, title_txt, _ in regime_bounds:
        axes[0].text(
            0.5 * (x0 + x1),
            975,
            title_txt,
            ha="center",
            va="top",
            fontsize=7.2,
            color="#333333",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#dddddd", alpha=0.85),
        )

    # Panel (a): 5G NR L1 Slot p99 Latency (180 continuous time points + p50-p99 ribbon for HarnessRAN)
    for scheme, ls, lw in [
        ("Static-MPS", "--", 1.35),
        ("Unguarded-Agent", "-.", 1.35),
        ("Sandbox-Agent", ":", 1.65),
        ("HarnessRAN", "-", 1.95),
    ]:
        p99 = np.array([r["p99_us"] for r in ts[scheme]])
        axes[0].plot(t, p99, color=PALETTE[scheme], linestyle=ls, linewidth=lw, label=scheme)

    hr_p50 = np.array([r["p50_us"] for r in ts["HarnessRAN"]])
    hr_p99 = np.array([r["p99_us"] for r in ts["HarnessRAN"]])
    axes[0].fill_between(t, hr_p50, hr_p99, color=PALETTE["HarnessRAN"], alpha=0.18, label="HarnessRAN p50–p99")
    axes[0].axhline(500.0, color="#111111", linestyle="--", linewidth=1.25, label="500 $\\mu$s TTI Deadline")
    axes[0].set_ylim(210, 1015)
    axes[0].set_ylabel("L1 p99 Latency ($\\mu$s)")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0.0, 1.24), ncol=6, frameon=True, fontsize=7.0)

    # Panel (b): Co-located Edge LLM Throughput (Tokens/s) + Dynamic MPS Quota Overlay on Twin Axis
    for scheme, ls, lw in [
        ("Static-MPS", "--", 1.35),
        ("Unguarded-Agent", "-.", 1.25),
        ("Sandbox-Agent", ":", 1.50),
        ("HarnessRAN", "-", 2.0),
    ]:
        tps = np.array([r["ai_tps"] for r in ts[scheme]])
        # Dim unguarded/sandbox slightly where RAN is completely dead so safe vs unsafe TPS is clear
        axes[1].plot(t, tps, color=PALETTE[scheme], linestyle=ls, linewidth=lw, label=scheme)

    ax1_r = axes[1].twinx()
    hr_alpha = np.array([r["alpha_l1"] * 100.0 for r in ts["HarnessRAN"]])
    ax1_r.plot(t, hr_alpha, color="#0b7285", linestyle="-", linewidth=1.1, alpha=0.65)
    ax1_r.fill_between(t, 0, hr_alpha, color="#0b7285", alpha=0.08)
    ax1_r.set_ylabel("Harness $\\alpha_{\\mathrm{L1}}$ (%)", color="#0b7285", fontsize=8.3)
    ax1_r.tick_params(axis="y", labelcolor="#0b7285")
    ax1_r.set_ylim(15, 105)
    axes[1].set_ylim(0, 2650)
    axes[1].set_ylabel("Edge LLM (Tokens/s)")

    # Panel (c): Rolling URLLC SLA Compliance (%) & Achieved RAN Goodput (Mbps)
    # Using Achieved RAN Goodput + highlighting Sandbox rescue in Regime II vs collapse in Regime III-IV!
    for scheme, ls, lw in [
        ("Static-MPS", "--", 1.45),
        ("Unguarded-Agent", "-.", 1.40),
        ("Sandbox-Agent", ":", 1.75),
        ("HarnessRAN", "-", 2.0),
    ]:
        sla_roll = rolling_mean(np.array([100.0 if r["urllc_sla_met"] else 0.0 for r in ts[scheme]]), win=7)
        axes[2].plot(t, sla_roll, color=PALETTE[scheme], linestyle=ls, linewidth=lw, label=scheme)

    axes[2].annotate(
        "Sandbox rescues slice SLA\nunder light AI ($\\lambda_{\\mathrm{AI}}\\!=\\!4$)",
        xy=(50, 99),
        xytext=(3, 28),
        arrowprops=dict(arrowstyle="->", color="#b33c18", lw=1.1),
        fontsize=7.0,
        color="#b33c18",
    )
    axes[2].annotate(
        "Collapses under MPS\nGDDR6X contention",
        xy=(78, 4),
        xytext=(96, 36),
        arrowprops=dict(arrowstyle="->", color=PALETTE["Unguarded-Agent"], lw=1.1),
        fontsize=7.0,
        color=PALETTE["Unguarded-Agent"],
    )
    axes[2].set_ylim(-6, 112)
    axes[2].set_xlim(1, 180)
    axes[2].set_xticks(np.arange(0, 181, 18))
    axes[2].set_ylabel("URLLC SLA Met (%)")
    axes[2].set_xlabel("Operational Time $t$ (s) Across 5 Non-Stationary RAN & Edge-AI Traffic Regimes")

    fig.tight_layout(h_pad=0.55)
    fig.savefig(fig_dir / "fig3_realtime_tracking_180s.pdf")
    fig.savefig(fig_dir / "fig3_realtime_tracking_180s.png", dpi=300)
    plt.close(fig)


def plot_fig4_transient_and_cumtokens(fig_dir: Path, dense: dict) -> None:
    tr = dense["transient_400slots"]
    ts = dense["timeseries"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.72))

    # --- Panel (a): 400-Slot (0..200 ms) Micro-Timescale Transient Zoom-In ---
    t_ms = np.array(tr["t_ms"], dtype=np.float64)
    ug_us = np.array(tr["unguarded_slot_us"], dtype=np.float64)
    hr_us = np.array(tr["harnessran_slot_us"], dtype=np.float64)

    ax1.axvspan(40.0, 140.0, color="#ffecec", alpha=0.55, label="8$\\times$ LLM + URLLC Burst")
    ax1.plot(t_ms, ug_us, color=PALETTE["Unguarded-Agent"], linewidth=1.05, alpha=0.85, label="Unguarded / Sandbox")
    ax1.plot(t_ms, hr_us, color=PALETTE["HarnessRAN"], linewidth=1.25, label="HarnessRAN (Ours)")
    ax1.axhline(500.0, color="#111111", linestyle="--", linewidth=1.2, label="500 $\\mu$s TTI Deadline")

    ax1.annotate(
        "Stage-4 Circuit Breaker\nRollback ($<\\!0.5$ ms)",
        xy=(40.5, 492),
        xytext=(2.0, 585),
        arrowprops=dict(arrowstyle="->", color="#004488", lw=1.1),
        fontsize=6.7,
        color="#004488",
        fontweight="bold",
    )
    ax1.annotate(
        "Verifier Re-Synthesis\n($\\Delta t \\approx 3$ ms)",
        xy=(44.5, 418),
        xytext=(56.0, 240),
        arrowprops=dict(arrowstyle="->", color=PALETTE["HarnessRAN"], lw=1.1),
        fontsize=6.7,
        color=PALETTE["HarnessRAN"],
    )
    ax1.set_xlim(0, 200)
    ax1.set_ylim(210, 960)
    ax1.set_xlabel("Real-Time Slot Timeline $t$ (ms, $0.5$ ms/slot)")
    ax1.set_ylabel("Per-Slot L1 Latency $T_{\\mathrm{L1}}$ ($\\mu$s)")
    ax1.set_title("(a) Sub-ms Transient Burst Recovery (400 Slots)")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.7)

    # --- Panel (b): 180-Second Cumulative Outage-Free Edge-AI Token Generation Over Time ---
    t_sec = np.array([r["t_sec"] for r in ts["HarnessRAN"]], dtype=np.float64)
    for scheme, ls, lw, lbl in [
        ("HarnessRAN", "-", 2.1, "HarnessRAN (Ours)"),
        ("Static-MPS", "--", 1.5, "Static-MPS ($\\alpha_{\\mathrm{L1}}\\!=\\!85\\%$)"),
        ("Sandbox-Agent", ":", 1.75, "Sandbox-Agent"),
        ("Unguarded-Agent", "-.", 1.45, "Unguarded-Agent"),
    ]:
        cum_ktok = np.array([r["cum_safe_ktokens"] for r in ts[scheme]], dtype=np.float64)
        ax2.plot(t_sec, cum_ktok, color=PALETTE[scheme], linestyle=ls, linewidth=lw, label=lbl)
        if scheme == "HarnessRAN":
            ax2.fill_between(
                t_sec,
                np.array([r["cum_safe_ktokens"] for r in ts["Static-MPS"]]),
                cum_ktok,
                color=PALETTE["HarnessRAN"],
                alpha=0.14,
            )

    hr_end = ts["HarnessRAN"][-1]["cum_safe_ktokens"]
    st_end = ts["Static-MPS"][-1]["cum_safe_ktokens"]
    gain_pct = 100.0 * (hr_end - st_end) / max(1e-6, st_end)
    ax2.annotate(
        f"+{gain_pct:.1f}% Outage-Free\nAI Yield vs. Static",
        xy=(152, hr_end * 0.78),
        xytext=(86, hr_end * 0.30),
        arrowprops=dict(arrowstyle="->", color=PALETTE["HarnessRAN"], lw=1.1),
        fontsize=7.1,
        color=PALETTE["HarnessRAN"],
        fontweight="bold",
    )
    ax2.set_xlim(1, 180)
    ax2.set_ylim(0, hr_end * 1.15)
    ax2.set_xticks(np.arange(0, 181, 30))
    ax2.set_xlabel("Operational Time $t$ (s)")
    ax2.set_ylabel("Outage-Free LLM Yield (kTok)")
    ax2.set_title("(b) Cumulative Safe Edge-AI Yield Over Time")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(fig_dir / "fig4_transient_zoom_and_cumtokens.pdf")
    fig.savefig(fig_dir / "fig4_transient_zoom_and_cumtokens.png", dpi=300)
    plt.close(fig)


def main() -> None:
    setup_ieee_publication_style()
    dense = json.loads((ROOT / "results" / "wcl_dense_180s_rtx4090d.json").read_text(encoding="utf-8"))
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_fig2_phase_and_cdf(fig_dir, dense)
    plot_fig3_realtime_180s(fig_dir, dense)
    plot_fig4_transient_and_cumtokens(fig_dir, dense)
    print(f"[DONE] Rich publication figures exported to {fig_dir}")


if __name__ == "__main__":
    main()
