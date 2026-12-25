"""Publication-grade matplotlib figures for CONSTELLATION-04 (Agg backend, PNG + SVG).

Uses the colorblind-safe Okabe-Ito palette, crisp non-overlapping annotations,
and strict cleanup via ``plt.close`` inside ``plt.rc_context``.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

from .frontier_scoring import summarize_arm_results
from .interfaces import DOMAINS, FALSIFYING_CONTROLS, PRIMARY_TOURNAMENT_ARMS, ROLE_IDS, PartyRunResult

# Colorblind-safe Okabe-Ito palette
OKABE_ITO: dict[str, str] = {
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#1F1F1F",
    "gray": "#6C757D",
}

ARM_COLORS: dict[str, str] = {
    "solo": OKABE_ITO["gray"],
    "dyad_bard_dps": OKABE_ITO["sky"],
    "triad_a_bard_dps_tank": OKABE_ITO["green"],
    "triad_b_bard_dps_rogue": OKABE_ITO["orange"],
    "quadrad": OKABE_ITO["blue"],
    "matched_budget_homogeneous": OKABE_ITO["purple"],
    "fixed_workflow_plus_counter": OKABE_ITO["black"],
    "ablation_ungrounded_role_veto": OKABE_ITO["vermillion"],
    "ablation_dps_rogue_tank": "#8C6D31",
    "ablation_dps_tank": "#A6761D",
    "ablation_dps_rogue": "#7570B3",
}

ARM_LABELS: dict[str, str] = {
    "solo": "Solo (DPS)",
    "dyad_bard_dps": "Dyad (B+D)",
    "triad_a_bard_dps_tank": "Triad A (B+D+T)",
    "triad_b_bard_dps_rogue": "Triad B (B+D+R)",
    "quadrad": "Quadrad (B+D+R+T)",
    "matched_budget_homogeneous": "Matched Homog.",
    "fixed_workflow_plus_counter": "Fixed+Counter",
    "ablation_ungrounded_role_veto": "Ungrounded Veto (Abl.)",
    "ablation_dps_rogue_tank": "Abl. No Bard",
    "ablation_dps_tank": "Abl. D+T",
    "ablation_dps_rogue": "Abl. D+R",
}

ROLE_DISPLAY: dict[str, str] = {
    "bard": "Bard",
    "dps": "DPS",
    "rogue": "Rogue",
    "tank": "Tank",
}

DOMAIN_DISPLAY: dict[str, str] = {
    "stagecraft": "Stagecraft",
    "annotation": "Annotation",
    "doc_retrieval": "Doc Retrieval",
}

CONTROL_COLUMN_ORDER: tuple[str, ...] = ("clean", "structured") + FALSIFYING_CONTROLS
CONTROL_COLUMN_LABELS: dict[str, str] = {
    "clean": "Clean",
    "structured": "Structured",
    "redundant_contributors": "Redundant\nContrib.",
    "false_vetoes": "False\nVetoes",
    "correlated_errors": "Correlated\nErrors",
    "scarce_evidence": "Scarce\nEvidence",
}

_RC_STYLE: dict[str, Any] = {
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#DCDCDC",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.8,
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#CCCCCC",
    "svg.fonttype": "none",
}


def _save_both(fig: plt.Figure, out_prefix: str | Path) -> dict[str, str]:
    prefix_str = str(out_prefix)
    png_path = Path(f"{prefix_str}.png")
    svg_path = Path(f"{prefix_str}.svg")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=160, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    return {"png": str(png_path), "svg": str(svg_path)}


def _get_arm_summaries(summary: Mapping[str, Any]) -> Mapping[str, Mapping[str, Any]]:
    if "arm_summaries" in summary and isinstance(summary["arm_summaries"], Mapping):
        return summary["arm_summaries"]
    return summary  # type: ignore[return-value]


def _get_2d_step_frontier(points: Sequence[tuple[float, float]]) -> tuple[list[float], list[float]]:
    """Compute ascending-cost upper-left stepped nondominated polyline for (cost, utility)."""
    if not points:
        return [], []
    # Sort by cost asc, utility desc
    ordered = sorted(points, key=lambda p: (p[0], -p[1]))
    nd: list[tuple[float, float]] = []
    best_u = -1e9
    for c, u in ordered:
        if u > best_u + 1e-12:
            nd.append((c, u))
            best_u = u
    xs: list[float] = []
    ys: list[float] = []
    for i, (c, u) in enumerate(nd):
        if i > 0:
            xs.append(c)
            ys.append(nd[i - 1][1])
        xs.append(c)
        ys.append(u)
    return xs, ys


def _spread_label_offsets(
    coords: Sequence[tuple[str, float, float]],
    x_span: float,
    y_span: float,
) -> dict[str, tuple[float, float]]:
    """Deterministic lightweight collision avoidance in display points for scatter labels."""
    offsets: dict[str, tuple[float, float]] = {}
    base_candidates = [
        (7, 6),
        (7, -12),
        (-6, 9),
        (-6, -13),
        (10, 0),
        (-10, 0),
        (0, 11),
        (0, -14),
    ]
    placed_norm: list[tuple[float, float]] = []
    xs_safe = max(x_span, 1e-6)
    ys_safe = max(y_span, 1e-6)
    for idx, (arm_id, x, y) in enumerate(sorted(coords, key=lambda t: (t[1], t[2], t[0]))):
        nx, ny = x / xs_safe, y / ys_safe
        close_count = sum(
            1 for px, py in placed_norm if abs(nx - px) < 0.14 and abs(ny - py) < 0.11
        )
        dx, dy = base_candidates[(close_count + idx) % len(base_candidates)]
        if close_count >= 2:
            dy += 10 * ((close_count // 2) * (1 if idx % 2 == 0 else -1))
        offsets[arm_id] = (dx, dy)
        placed_norm.append((nx, ny))
    return offsets


# ---------------------------------------------------------------------------
# Figure 1: Pareto frontier (C vs U, size=R_worst) & per-domain grouped bars
# ---------------------------------------------------------------------------

def plot_tournament_pareto_and_domains(
    summary_eq_budget: Mapping[str, Any],
    out_prefix: str | Path,
) -> dict[str, str]:
    """Render Panel A (3D-encoded Pareto scatter) and Panel B (per-domain grouped bars)."""
    arms = _get_arm_summaries(summary_eq_budget)
    frontiers = summary_eq_budget.get("frontiers") if isinstance(summary_eq_budget, Mapping) else None
    nondom_3d = set()
    if isinstance(frontiers, Mapping):
        nondom_3d = set(frontiers.get("full_set_frontier", {}).get("nondominated", []))

    plot_arm_ids = [a for a in PRIMARY_TOURNAMENT_ARMS if a in arms]
    if "ablation_ungrounded_role_veto" in arms:
        plot_arm_ids.append("ablation_ungrounded_role_veto")
    for extra in sorted(arms.keys()):
        if extra not in plot_arm_ids and not extra.startswith("_"):
            # Include any remaining primary/ablation arms if custom synthetic dict passed
            if extra.startswith("ablation_"):
                continue
            plot_arm_ids.append(extra)

    with plt.rc_context(_RC_STYLE):
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.6, 5.4))
        fig.subplots_adjust(wspace=0.28, bottom=0.22, top=0.84)

        # Panel A: Cost C (x) vs Verified Utility U (y), marker size encodes R_worst
        coords_for_labels: list[tuple[str, float, float]] = []
        primary_pts_for_step: list[tuple[float, float]] = []
        all_cs: list[float] = []
        all_us: list[float] = []

        for arm_id in plot_arm_ids:
            s = arms[arm_id]
            c_val = float(s.get("mean_total_cost_units", s.get("C", 0.0)))
            u_val = float(s.get("mean_verified_utility", s.get("U", 0.0)))
            rw_val = float(s.get("R_worst") if s.get("R_worst") is not None else u_val)
            all_cs.append(c_val)
            all_us.append(u_val)
            coords_for_labels.append((arm_id, c_val, u_val))

            is_neg_ctrl = arm_id == "ablation_ungrounded_role_veto"
            is_nd = (arm_id in nondom_3d) if nondom_3d else (not is_neg_ctrl)
            color = ARM_COLORS.get(arm_id, OKABE_ITO["gray"])
            size = 75 + 260 * max(0.0, min(1.0, rw_val))

            if is_neg_ctrl:
                ax_a.scatter(
                    c_val,
                    u_val,
                    s=size,
                    marker="X",
                    facecolor="none",
                    edgecolor=color,
                    linewidths=2.0,
                    zorder=5,
                    label=f"{ARM_LABELS.get(arm_id, arm_id)} (neg. ctrl)",
                )
            else:
                ax_a.scatter(
                    c_val,
                    u_val,
                    s=size,
                    marker="o" if is_nd else "s",
                    facecolor=color,
                    edgecolor="#1F1F1F" if is_nd else "white",
                    linewidths=1.4 if is_nd else 0.7,
                    alpha=0.92,
                    zorder=4 if is_nd else 3,
                    label=ARM_LABELS.get(arm_id, arm_id),
                )
                primary_pts_for_step.append((c_val, u_val))

        step_x, step_y = _get_2d_step_frontier(primary_pts_for_step)
        if step_x:
            ax_a.plot(
                step_x,
                step_y,
                linestyle="-",
                color=OKABE_ITO["blue"],
                linewidth=1.5,
                alpha=0.65,
                zorder=2,
                label="2D (C, U) upper frontier",
            )

        x_span = (max(all_cs) - min(all_cs)) if all_cs else 1.0
        y_span = (max(all_us) - min(all_us)) if all_us else 1.0
        offsets = _spread_label_offsets(coords_for_labels, x_span, y_span)
        # Explicit clean offsets for common tournament arm positions to prevent overlap
        preferred_offsets: dict[str, tuple[float, float, str]] = {
            "solo": (-10, -24, "left"),
            "dyad_bard_dps": (10, 14, "left"),
            "fixed_workflow_plus_counter": (12, 2, "left"),
            "triad_b_bard_dps_rogue": (12, -2, "left"),
            "triad_a_bard_dps_tank": (-12, -14, "right"),
            "quadrad": (12, 12, "left"),
            "matched_budget_homogeneous": (10, 14, "left"),
            "ablation_ungrounded_role_veto": (6, -18, "left"),
        }
        for arm_id, c_val, u_val in coords_for_labels:
            s = arms[arm_id]
            rw_val = float(s.get("R_worst") if s.get("R_worst") is not None else u_val)
            if arm_id in preferred_offsets:
                dx, dy, ha = preferred_offsets[arm_id]
            else:
                dx, dy = offsets[arm_id]
                ha = "left" if dx >= 0 else "right"
            short = ARM_LABELS.get(arm_id, arm_id).replace(" (B+D+R+T)", "").replace(" (B+D+T)", "").replace(" (B+D+R)", "").replace(" (B+D)", "").replace(" (Abl.)", "")
            ax_a.annotate(
                f"{short}\n(R={rw_val:.2f})",
                xy=(c_val, u_val),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.3,
                ha=ha,
                va="center",
                color="#222222",
                arrowprops={"arrowstyle": "-", "color": "#BBBBBB", "lw": 0.6} if abs(dx) > 8 or abs(dy) > 11 else None,
            )

        pad_x = max(0.18, x_span * 0.22)
        ax_a.set_xlim(min(all_cs) - pad_x, max(all_cs) + pad_x)
        ax_a.set_ylim(-0.04, 1.08)
        ax_a.set_xlabel("Mean Composite Cost C (lower is better)")
        ax_a.set_ylabel("Hard-Floor-Gated Verified Utility U")
        ax_a.set_title("A. Pareto Frontier (size ∝ R_worst)")
        ax_a.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            ncol=2,
            fontsize=7.8,
        )

        # Panel B: Grouped bar chart of per-domain verified utility across primary arms
        primary_present = [a for a in PRIMARY_TOURNAMENT_ARMS if a in arms]
        domains_present = [d for d in DOMAINS if any(d in arms[a].get("by_domain", {}) for a in primary_present)]
        dom_colors = [OKABE_ITO["blue"], OKABE_ITO["green"], OKABE_ITO["orange"]]

        n_arms = len(primary_present)
        n_doms = max(1, len(domains_present))
        bar_w = 0.78 / n_doms
        xs = list(range(n_arms))

        for d_idx, dom in enumerate(domains_present):
            vals = [
                float(arms[a].get("by_domain", {}).get(dom, {}).get("mean_verified_utility", 0.0))
                for a in primary_present
            ]
            pos = [x + (d_idx - (n_doms - 1) / 2.0) * bar_w for x in xs]
            ax_b.bar(
                pos,
                vals,
                width=bar_w * 0.94,
                color=dom_colors[d_idx % len(dom_colors)],
                edgecolor="white",
                linewidth=0.5,
                label=DOMAIN_DISPLAY.get(dom, dom),
                zorder=3,
            )

        ax_b.set_xticks(xs)
        ax_b.set_xticklabels(
            [ARM_LABELS.get(a, a) for a in primary_present],
            rotation=24,
            ha="right",
            fontsize=8.2,
        )
        ax_b.set_ylim(0.0, 1.08)
        ax_b.set_ylabel("Mean Verified Utility U")
        ax_b.set_title("B. Per-Domain Verified Utility (Primary Arms)")
        ax_b.grid(axis="x", visible=False)
        ax_b.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.24),
            ncol=3,
            fontsize=8.4,
        )

        fig.suptitle(
            "CONSTELLATION-04: Equal-Budget Tournament Pareto Frontier & Domain Breakdown",
            fontsize=12.5,
            fontweight="bold",
            y=0.95,
        )
        try:
            return _save_both(fig, out_prefix)
        finally:
            plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: 4-player Shapley decomposition + step-up / role-removal MCR
# ---------------------------------------------------------------------------

def _extract_mcr_dict(summary: Mapping[str, Any]) -> Mapping[str, Any]:
    if "marginal_contributions_and_shapley" in summary:
        return summary["marginal_contributions_and_shapley"]
    return summary


def _collect_delta_entries(mcr: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    entries: dict[str, Mapping[str, Any]] = {}
    for row in mcr.get("step_up_ladder", []):
        key = f"{row['from_arm']}->{row['to_arm']}"
        entries[key] = row
    for label, row in mcr.get("leave_one_out_role_removals", {}).items():
        entries[label] = row
    return entries


def plot_role_removal_and_shapley_mcr(
    summary_eq_budget: Mapping[str, Any],
    summary_scaled_budget: Mapping[str, Any],
    out_prefix: str | Path,
) -> dict[str, str]:
    """Render Panel A (exact 4-player Shapley) and Panel B (ΔU and ΔC eq vs scaled budget)."""
    mcr_eq = _extract_mcr_dict(summary_eq_budget)
    mcr_sc = _extract_mcr_dict(summary_scaled_budget)
    sh_eq = mcr_eq.get("shapley", {}) or {}
    sh_sc = mcr_sc.get("shapley", {}) or {}

    delta_specs = [
        ("solo->dyad_bard_dps", "+Bard\n(Solo→Dyad)"),
        ("dyad_bard_dps->triad_a_bard_dps_tank", "+Tank\n(Dyad→TriA)"),
        ("dyad_bard_dps->triad_b_bard_dps_rogue", "+Rogue\n(Dyad→TriB)"),
        ("triad_a_bard_dps_tank->quadrad", "+Rogue\n(TriA→Quad)"),
        ("triad_b_bard_dps_rogue->quadrad", "+Tank\n(TriB→Quad)"),
        ("drop_tank", "Keep Tank\n(Quad−TriB)"),
        ("drop_rogue", "Keep Rogue\n(Quad−TriA)"),
        ("drop_bard", "Keep Bard\n(Quad−NoB)"),
        ("ungrounded_veto_security_ablation", "Grounded\nvs Ungr."),
    ]
    eq_entries = _collect_delta_entries(mcr_eq)
    sc_entries = _collect_delta_entries(mcr_sc)
    active_specs = [
        (k, lbl) for k, lbl in delta_specs if k in eq_entries or k in sc_entries
    ]

    with plt.rc_context(_RC_STYLE):
        fig = plt.figure(figsize=(14.4, 6.2))
        gs = GridSpec(2, 2, width_ratios=[1.0, 1.55], height_ratios=[1.0, 0.92], wspace=0.25, hspace=0.22)
        ax_sh = fig.add_subplot(gs[:, 0])
        ax_du = fig.add_subplot(gs[0, 1])
        ax_dc = fig.add_subplot(gs[1, 1], sharex=ax_du)

        # Panel A: Exact 4-player Shapley decomposition
        r_xs = list(range(len(ROLE_IDS)))
        w = 0.20
        phi_u_eq = [float((sh_eq.get("phi_U") or {}).get(r, 0.0)) for r in ROLE_IDS]
        phi_r_eq = [float((sh_eq.get("phi_R_worst") or {}).get(r, 0.0)) for r in ROLE_IDS]
        phi_u_sc = [float((sh_sc.get("phi_U") or {}).get(r, 0.0)) for r in ROLE_IDS]
        phi_r_sc = [float((sh_sc.get("phi_R_worst") or {}).get(r, 0.0)) for r in ROLE_IDS]

        ax_sh.bar([x - 1.5 * w for x in r_xs], phi_u_eq, width=w * 0.92, color=OKABE_ITO["blue"], label="ϕ(U) Equal (2400)", zorder=3)
        ax_sh.bar([x - 0.5 * w for x in r_xs], phi_r_eq, width=w * 0.92, color=OKABE_ITO["sky"], hatch="//", edgecolor="#2B4C65", linewidth=0.5, label="ϕ(R_worst) Equal (2400)", zorder=3)
        ax_sh.bar([x + 0.5 * w for x in r_xs], phi_u_sc, width=w * 0.92, color=OKABE_ITO["green"], label="ϕ(U) Scaled (4800)", zorder=3)
        ax_sh.bar([x + 1.5 * w for x in r_xs], phi_r_sc, width=w * 0.92, color=OKABE_ITO["orange"], hatch="..", edgecolor="#6B4A00", linewidth=0.5, label="ϕ(R_worst) Scaled (4800)", zorder=3)
        ax_sh.axhline(0.0, color="#333333", linewidth=0.9, zorder=2)

        ax_sh.set_xticks(r_xs)
        ax_sh.set_xticklabels([ROLE_DISPLAY.get(r, r) for r in ROLE_IDS], fontsize=9.5)
        ax_sh.set_ylabel("Exact Shapley Contribution")
        ax_sh.set_title("A. Exact 4-Player Coalition Shapley Values")
        ax_sh.grid(axis="x", visible=False)
        ax_sh.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, fontsize=7.9)

        # Panel B (top): ΔU equal vs scaled; Panel B (bottom): ΔCost C equal vs scaled
        d_xs = list(range(len(active_specs)))
        bw = 0.36
        du_eq = [float(eq_entries.get(k, {}).get("delta_U", 0.0)) for k, _ in active_specs]
        du_sc = [float(sc_entries.get(k, {}).get("delta_U", 0.0)) for k, _ in active_specs]
        dc_eq = [float(eq_entries.get(k, {}).get("delta_C", 0.0)) for k, _ in active_specs]
        dc_sc = [float(sc_entries.get(k, {}).get("delta_C", 0.0)) for k, _ in active_specs]

        ax_du.bar([x - bw / 2 for x in d_xs], du_eq, width=bw * 0.92, color=OKABE_ITO["blue"], label="Equal budget (2400 tok)", zorder=3)
        ax_du.bar([x + bw / 2 for x in d_xs], du_sc, width=bw * 0.92, color=OKABE_ITO["green"], label="Scaled budget (4800 tok)", zorder=3)
        ax_du.axhline(0.0, color="#333333", linewidth=0.9, zorder=2)
        max_du = max([abs(v) for v in du_eq + du_sc] + [0.05])
        min_du = min(du_eq + du_sc + [0.0])
        ax_du.set_ylim(min_du - 0.015 if min_du < 0 else -0.005, max_du * 1.32)
        ax_du.set_ylabel("Δ Verified Utility U")
        ax_du.set_title("B. Step-Up Ladder & Role-Removal Marginal Gains (ΔU and ΔCost C)")
        ax_du.grid(axis="x", visible=False)
        ax_du.tick_params(axis="x", labelbottom=False)
        ax_du.legend(loc="upper left", fontsize=8.0, ncol=2)

        ax_dc.bar([x - bw / 2 for x in d_xs], dc_eq, width=bw * 0.92, color=OKABE_ITO["blue"], alpha=0.80, zorder=3)
        ax_dc.bar([x + bw / 2 for x in d_xs], dc_sc, width=bw * 0.92, color=OKABE_ITO["green"], alpha=0.80, zorder=3)
        ax_dc.axhline(0.0, color="#333333", linewidth=0.9, zorder=2)
        ax_dc.set_ylabel("Δ Composite Cost C")
        ax_dc.set_xticks(d_xs)
        ax_dc.set_xticklabels([lbl for _, lbl in active_specs], rotation=22, ha="right", fontsize=7.8)
        ax_dc.grid(axis="x", visible=False)

        # Separator between step-up ladder (first 5) and leave-one-out removals
        ladder_count = sum(1 for k, _ in active_specs if "->" in k)
        if 0 < ladder_count < len(active_specs):
            ax_du.axvline(ladder_count - 0.5, color="#999999", linestyle=":", linewidth=1.1)
            ax_dc.axvline(ladder_count - 0.5, color="#999999", linestyle=":", linewidth=1.1)

        fig.suptitle(
            "CONSTELLATION-04: Shapley Attribution, Step-Up Ladder, & Role-Removal MCR",
            fontsize=12.5,
            fontweight="bold",
            y=0.97,
        )
        fig.subplots_adjust(top=0.88, bottom=0.18, left=0.07, right=0.98)
        try:
            return _save_both(fig, out_prefix)
        finally:
            plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Falsifying controls heatmap + correlation rho phase boundary
# ---------------------------------------------------------------------------

def _normalize_rho_records(
    rho_sweep_records: Any,
) -> dict[str, list[tuple[float, float, float]]]:
    """Return ``arm_id -> sorted [(rho, U, R_worst), ...]`` from flexible input formats."""
    series: dict[str, list[tuple[float, float, float]]] = defaultdict(list)

    if isinstance(rho_sweep_records, Mapping):
        for rho_key, arm_map in rho_sweep_records.items():
            rho = float(rho_key)
            inner = _get_arm_summaries(arm_map) if isinstance(arm_map, Mapping) else {}
            for arm_id, m in inner.items():
                if not isinstance(m, Mapping):
                    continue
                u = float(m.get("mean_verified_utility", m.get("U", 0.0)))
                rw = float(m.get("R_worst") if m.get("R_worst") is not None else u)
                series[str(arm_id)].append((rho, u, rw))
    elif isinstance(rho_sweep_records, (list, tuple)) and rho_sweep_records:
        first = rho_sweep_records[0]
        if isinstance(first, PartyRunResult):
            by_rho: dict[float, list[PartyRunResult]] = defaultdict(list)
            for rec in rho_sweep_records:
                by_rho[float(rec.error_correlation)].append(rec)
            for rho, recs in sorted(by_rho.items()):
                sm = summarize_arm_results(recs)
                for arm_id, m in sm.items():
                    u = float(m["mean_verified_utility"])
                    rw = float(m["R_worst"] if m["R_worst"] is not None else u)
                    series[arm_id].append((rho, u, rw))
        elif isinstance(first, Mapping):
            grouped: dict[tuple[str, float], list[tuple[float, float]]] = defaultdict(list)
            for rec in rho_sweep_records:
                arm_id = str(rec["arm_id"])
                rho = float(rec.get("rho", rec.get("error_correlation", 0.0)))
                u = float(rec.get("U", rec.get("mean_verified_utility", 0.0)))
                rw = float(rec.get("R_worst") if rec.get("R_worst") is not None else u)
                grouped[(arm_id, rho)].append((u, rw))
            for (arm_id, rho), pairs in sorted(grouped.items()):
                mean_u = sum(p[0] for p in pairs) / len(pairs)
                mean_rw = sum(p[1] for p in pairs) / len(pairs)
                series[arm_id].append((rho, mean_u, mean_rw))

    return {arm: sorted(pts, key=lambda t: t[0]) for arm, pts in series.items()}


def plot_falsifying_controls_and_correlation_phase(
    summary_eq_budget: Mapping[str, Any],
    rho_sweep_records: Any,
    out_prefix: str | Path,
) -> dict[str, str]:
    """Render Panel A (controls heatmap) and Panel B (correlation rho phase-boundary curve)."""
    arms = _get_arm_summaries(summary_eq_budget)
    row_order = [a for a in PRIMARY_TOURNAMENT_ARMS if a in arms]
    if "ablation_ungrounded_role_veto" in arms:
        row_order.append("ablation_ungrounded_role_veto")

    cols = list(CONTROL_COLUMN_ORDER)
    matrix: list[list[float]] = []
    for arm_id in row_order:
        rc = arms[arm_id].get("by_regime_class", {})
        bc = arms[arm_id].get("by_control", {})
        row_vals: list[float] = []
        for col in cols:
            src = rc.get(col) if col in rc else bc.get(col)
            if src is None:
                row_vals.append(float("nan"))
            else:
                row_vals.append(float(src.get("mean_verified_utility", src.get("U", 0.0))))
        matrix.append(row_vals)

    series = _normalize_rho_records(rho_sweep_records)
    phase_arms = [
        "solo",
        "matched_budget_homogeneous",
        "fixed_workflow_plus_counter",
        "triad_a_bard_dps_tank",
        "triad_b_bard_dps_rogue",
        "quadrad",
    ]
    phase_arms_present = [a for a in phase_arms if a in series]

    with plt.rc_context(_RC_STYLE):
        fig = plt.figure(figsize=(14.4, 5.8))
        gs = GridSpec(2, 2, width_ratios=[1.12, 1.25], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.18)
        ax_hm = fig.add_subplot(gs[:, 0])
        ax_u = fig.add_subplot(gs[0, 1])
        ax_r = fig.add_subplot(gs[1, 1], sharex=ax_u)

        # Panel A: Heatmap (arms × clean/structured/4 falsifying controls)
        cmap = plt.get_cmap("cividis").with_extremes(bad="#EEEEEE")
        im = ax_hm.imshow(matrix, aspect="auto", cmap=cmap, vmin=0.0, vmax=1.0)
        ax_hm.grid(False)
        ax_hm.set_xticks(list(range(len(cols))))
        ax_hm.set_xticklabels([CONTROL_COLUMN_LABELS[c] for c in cols], fontsize=8.0)
        ax_hm.set_yticks(list(range(len(row_order))))
        ax_hm.set_yticklabels([ARM_LABELS.get(a, a) for a in row_order], fontsize=8.3)
        ax_hm.set_title("A. Verified Utility U Across Controls & Regimes")
        for r_idx, r_vals in enumerate(matrix):
            for c_idx, val in enumerate(r_vals):
                if val != val:  # NaN
                    txt, color = "n/a", "#555555"
                else:
                    txt = f"{val:.2f}"
                    color = "#111111" if val > 0.62 else "white"
                ax_hm.text(c_idx, r_idx, txt, ha="center", va="center", fontsize=8.0, fontweight="bold", color=color)
        cbar = fig.colorbar(im, ax=ax_hm, fraction=0.045, pad=0.03)
        cbar.set_label("Mean Verified Utility U", fontsize=8.5)

        # Panel B: Correlation rho phase-boundary curve (U top, R_worst bottom)
        all_rhos = sorted({pt[0] for a in phase_arms_present for pt in series[a]})
        party_set = [a for a in ("quadrad", "triad_a_bard_dps_tank", "triad_b_bard_dps_rogue") if a in series]
        simple_set = [a for a in ("solo", "fixed_workflow_plus_counter") if a in series]

        if len(all_rhos) >= 2 and party_set and simple_set:
            lookup = {a: {pt[0]: (pt[1], pt[2]) for pt in series[a]} for a in phase_arms_present}
            for i in range(len(all_rhos)):
                rho = all_rhos[i]
                left = (all_rhos[i - 1] + rho) / 2.0 if i > 0 else rho - (all_rhos[1] - rho) / 2.0
                right = (rho + all_rhos[i + 1]) / 2.0 if i < len(all_rhos) - 1 else rho + (rho - all_rhos[i - 1]) / 2.0
                left = max(0.0, left)
                right = min(1.0, right)
                p_us = [lookup[a][rho][0] for a in party_set if rho in lookup[a]]
                s_us = [lookup[a][rho][0] for a in simple_set if rho in lookup[a]]
                if p_us and s_us:
                    shade_color = OKABE_ITO["green"] if max(p_us) > max(s_us) + 1e-9 else OKABE_ITO["orange"]
                    ax_u.axvspan(left, right, color=shade_color, alpha=0.11, zorder=0)
                    ax_r.axvspan(left, right, color=shade_color, alpha=0.11, zorder=0)

        linestyles = {
            "solo": ":",
            "matched_budget_homogeneous": "--",
            "fixed_workflow_plus_counter": "-.",
            "triad_a_bard_dps_tank": "-",
            "triad_b_bard_dps_rogue": "-",
            "quadrad": "-",
        }
        for arm_id in phase_arms_present:
            pts = series[arm_id]
            xs = [p[0] for p in pts]
            us = [p[1] for p in pts]
            rws = [p[2] for p in pts]
            color = ARM_COLORS.get(arm_id, OKABE_ITO["gray"])
            ls = linestyles.get(arm_id, "-")
            lw = 2.2 if arm_id == "quadrad" else 1.6
            ax_u.plot(xs, us, marker="o", markersize=4.5, linewidth=lw, linestyle=ls, color=color, label=ARM_LABELS.get(arm_id, arm_id), zorder=3)
            ax_r.plot(xs, rws, marker="s", markersize=4.0, linewidth=lw, linestyle=ls, color=color, zorder=3)

        ax_u.set_ylim(-0.04, 1.06)
        ax_r.set_ylim(-0.04, 1.06)
        ax_u.set_xlim(-0.02, 1.02)
        ax_u.set_ylabel("Verified Utility U")
        ax_r.set_ylabel("Worst-Slice R_worst")
        ax_r.set_xlabel("Error Correlation ρ")
        ax_u.set_title("B. Correlation Phase Boundary (ρ ∈ [0, 1])")
        ax_u.tick_params(axis="x", labelbottom=False)

        handles, labels = ax_u.get_legend_handles_labels()
        handles.extend(
            [
                Patch(facecolor=OKABE_ITO["green"], alpha=0.22, edgecolor="none", label="Party > Solo & Fixed+Ctr"),
                Patch(facecolor=OKABE_ITO["orange"], alpha=0.22, edgecolor="none", label="Solo / Fixed+Ctr ≥ Party"),
            ]
        )
        labels.extend(["Party > Solo & Fixed+Ctr", "Solo / Fixed+Ctr ≥ Party"])
        ax_r.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.28),
            ncol=3,
            fontsize=7.6,
        )

        fig.suptitle(
            "CONSTELLATION-04: Falsifying Controls & Error-Correlation Phase Boundary",
            fontsize=12.5,
            fontweight="bold",
            y=0.97,
        )
        fig.subplots_adjust(top=0.88, bottom=0.22, left=0.11, right=0.98)
        try:
            return _save_both(fig, out_prefix)
        finally:
            plt.close(fig)
