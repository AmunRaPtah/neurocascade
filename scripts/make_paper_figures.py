#!/usr/bin/env python3
"""Generate the publication display items (F1-F4, T1) for paper/manuscript.md.

Every plotted number is a literal copied from docs/validation-ledger.md (row ids
in comments), src/neurocascade/benchmark/conformal_bands.json / results/P30.3.json,
or the manuscript text. Nothing is estimated. Run: python3 scripts/make_paper_figures.py
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import textwrap

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "paper", "figures")
os.makedirs(OUT, exist_ok=True)

# Okabe-Ito colourblind-safe palette
BLUE, ORANGE, GREEN, VERM, SKY, PINK, YEL, BLACK = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7", "#F0E442", "#000000")
GREY, LGREY, DGREY = "#8c8c8c", "#e6e6e6", "#4d4d4d"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 10.5, "axes.labelsize": 11, "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def box(ax, x, y, w, h, text, fc="white", ec=BLACK, ls="-", fs=10, lw=1.4, tc=BLACK, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, p0, p1, color=BLACK, ls="-", lw=1.4):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=13, color=color,
                                 lw=lw, ls=ls, shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------- F1
def fig1():
    # Causal cascade (manuscript sec 2-3): oral dose -> PK exposure -> brain partition (Kp,uu)
    # -> receptor binding (in-vivo potency constant) -> receptor occupancy (validated output).
    # Active-metabolite handling is a pre-layer entry condition (refusal reason for risperidone,
    # aripiprazole, row V8), not a causal layer. Downstream layers: manuscript sec 2.
    fig, ax = plt.subplots(figsize=(16, 6.4))
    ax.set_xlim(0, 16); ax.set_ylim(0, 6.4); ax.axis("off")
    yb, h = 3.7, 1.6
    box(ax, 0.05, yb + 0.3, 1.35, 1.0, "Input:\ncompound +\noral dose", fc=LGREY, fs=9.5)
    box(ax, 1.75, yb + 0.1, 1.75, 1.4, "Entry check\n(not a causal layer)\nActive-metabolite\nhandling resolved?",
        fc="#dbeaf6", ec=BLUE, fs=8.6)
    arrow(ax, (1.40, yb + 0.8), (1.75, yb + 0.8))
    layers = [("Layer 1", "Pharmacokinetics", "plasma exposure from oral\ndose; species- and route-\nappropriate PK record"),
              ("Layer 2", "Brain partition", "Kp,uu: receptor sits behind\nthe blood-brain barrier;\nbrain-partition record"),
              ("Layer 3", "Receptor binding", "in-vivo potency constant\n(EC50 / Ki) on a defined\nbasis"),
              ("Layer 4", "Receptor occupancy", "VALIDATED OUTPUT:\nsteady-state striatal\nD2 occupancy")]
    x0, w, gap = 3.85, 2.1, 0.3
    arrow(ax, (3.50, yb + 0.8), (x0, yb + 0.8))
    for i, (L, name, req) in enumerate(layers):
        x = x0 + i * (w + gap)
        last = i == 3
        box(ax, x, yb, w, h, f"{L}\n{name}\n{req}", fc="#d6f0e6" if last else "#fdf1d6",
            ec=GREEN if last else ORANGE, fs=8.2, lw=2.0 if last else 1.4)
        if i < 3:
            arrow(ax, (x + w, yb + 0.8), (x + w + gap, yb + 0.8))
        arrow(ax, (x + w / 2, yb), (x + w / 2, 2.55), color=VERM)
        ax.text(x + w / 2 + 0.07, 3.1, "gate: record\nabsent", color=VERM, fontsize=8, va="center")
    arrow(ax, (1.75 + 0.875, yb + 0.1), (1.75 + 0.875, 2.55), color=VERM)
    ax.text(1.75 + 0.95, 3.1, "gate: unresolved", color=VERM, fontsize=8, va="center")
    box(ax, 1.75, 1.55, 11.4, 0.95,
        "REFUSE: name every missing layer, return no number\n(no default, no borrowed value, no interpolation)",
        fc="#f8dccd", ec=VERM, bold=True, fs=9.5)
    ax.text(1.75, 1.3, "Refusal is a first-class provenance outcome, never a silently substituted number",
            fontsize=8.8, color=VERM, va="top")
    xe = x0 + 3 * (w + gap) + w
    arrow(ax, (xe, yb + 0.8), (xe + 0.4, yb + 0.8), color=GREEN)
    box(ax, 13.55, yb + 0.05, 2.2, 1.5, "EMIT with tags:\nbasis, same-drug /\nsame-regimen,\nspecies, validation\nstatus", fc="#d6f0e6", ec=GREEN, fs=8.4)
    ax.text(14.65, yb - 0.1, "all gates passed", ha="center", va="top", fontsize=8.5, color=GREEN)
    ax.text(14.65, yb - 0.55, "Cleared today:\nhaloperidol,\nolanzapine only", ha="center", va="top", fontsize=8.6, color=DGREY)
    box(ax, 7.5, 0.05, 8.25, 0.8,
        "Downstream layers, gated off (illustrative, not validated): effect-site kinetics, occupancy-to-effect\n"
        "transducer, circuit dynamics, inter-circuit coupling, behavioral readout",
        fc="white", ec=GREY, ls="--", tc=DGREY, fs=8.4, lw=1.2)
    arrow(ax, (15.4, 1.55), (15.4, 0.85), color=GREY, ls="--", lw=1.2)
    ax.text(0.05, 0.45, "Validated segment ends at\nsteady-state striatal D2 occupancy", fontsize=8.6, color=DGREY, va="center")
    ax.set_title("Gated causal cascade: refuse at any layer, or emit with validation tags", loc="left", fontsize=12, fontweight="bold")
    save(fig, "F1-architecture")


# ---------------------------------------------------------------- F2
def fig2():
    # Row V8 (docs/validation-ledger.md; manuscript sec 4.4)
    scored = [("Haloperidol", (2.89, 5.56), (1.0, 15.0), "+0.0149"),
              ("Olanzapine", (5.77, 16.4), (10.0, 20.0), "−0.1625")]
    refused = [("Paliperidone", "pharmacokinetics"), ("Quetiapine", "pharmacokinetics"),
               ("Ziprasidone", "pharmacokinetics"), ("Clozapine", "pharmacokinetics"),
               ("Risperidone", "unresolved active-metabolite layer"),
               ("Aripiprazole", "unresolved active-metabolite layer")]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.set_xscale("log"); ax.set_xlim(0.7, 40)
    n = 8
    ax.set_ylim(-0.7, n - 0.2)
    for i, (d, w, lab, e) in enumerate(scored):
        y = n - 1 - i
        ax.barh(y, lab[1] - lab[0], left=lab[0], height=0.26, color=LGREY, ec=GREY, lw=1, zorder=2,
                label="FDA label adult oral range" if i == 0 else None)
        ax.barh(y, w[1] - w[0], left=w[0], height=0.5, color=BLUE, alpha=0.9, zorder=3,
                label="Predicted window (occupancy 0.65–0.78)" if i == 0 else None)
        ax.text(0.62, y, d, ha="right", va="center", fontsize=11, fontweight="bold",
                transform=ax.get_yaxis_transform() if False else ax.transData)
        ax.text(lab[1] * 1.08, y, f"pred {w[0]}–{w[1]} mg vs label {lab[0]}–{lab[1]} mg\nlog-error {e}",
                va="center", fontsize=9, color=DGREY) if lab[1] < 18 else \
            ax.text(21.5, y, f"pred {w[0]}–{w[1]} mg\nvs label {lab[0]}–{lab[1]} mg\nlog-error {e}",
                    va="center", fontsize=9, color=DGREY)
    for j, (d, layer) in enumerate(refused):
        y = n - 3 - j
        ax.add_patch(Rectangle((0.7, y - 0.36), 40 - 0.7, 0.72, fc="#5a5a5a", ec="none", zorder=2))
        ax.text(0.62, y, d, ha="right", va="center", fontsize=11, fontweight="bold")
        ax.text(0.78, y, f"REFUSED, unscored. Missing layer: {layer}", va="center", color="white",
                fontsize=10, zorder=3)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xticks([1, 2, 5, 10, 20]); ax.set_xticklabels(["1", "2", "5", "10", "20"])
    ax.set_xlabel("Once-daily oral dose (mg/day, log scale)")
    ax.legend(loc="upper center", frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.set_title("Pre-registered dose-window test, eight antipsychotics (row V8):\n"
                 "2 scored (2 pass), 6 refused", loc="left", fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(left=0.17)
    save(fig, "F2-refusal-panel")


# ---------------------------------------------------------------- F3
def fig3():
    import numpy as np
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.9), gridspec_kw={"width_ratios": [1.15, 1, 1.05]})
    # ---- A: dose -> steady-state occupancy anchors (V8 windows; V4 Kapur 1996 2 mg)
    ax = axs[0]
    ax.axhspan(0.65, 0.78, color=SKY, alpha=0.25, zorder=0)
    ax.text(0.98, 0.715, "target window 0.65–0.78", fontsize=9, color=BLUE, va="center")
    # haloperidol window endpoints
    ax.plot([2.89, 5.56], [0.65, 0.78], "o", color=BLUE, ms=8, ls="none", zorder=4, label="Haloperidol window endpoints (V8)")
    ax.plot([5.77, 16.4], [0.65, 0.78], "s", color=ORANGE, ms=8, ls="none", zorder=4, label="Olanzapine window endpoints (V8)")
    for x, y, c in [(2.89, .65, BLUE), (5.56, .78, BLUE), (5.77, .65, ORANGE), (16.4, .78, ORANGE)]:
        ax.annotate(f"{x} mg", (x, y), textcoords="offset points", xytext=(-4, -16 if y < .7 else 8), fontsize=8.5, color=c, ha="center")
    # V4: 2 mg/day haloperidol, Kapur 1996
    ax.errorbar([2.0], [(0.53 + 0.74) / 2], yerr=[[(0.53 + 0.74) / 2 - 0.53], [0.74 - (0.53 + 0.74) / 2]], fmt="none",
                ecolor=GREEN, capsize=4, lw=1.6, zorder=3, label="Kapur 1996 reported range, 2 mg (V4)")
    ax.plot([2.0], [0.5635], "D", color=GREEN, ms=7, zorder=4, label="Model steady-state mean 0.5635 (V4)")
    ax.plot([2.0], [0.5253], "v", color=VERM, ms=7, zorder=4, label="Model single-dose peak 0.5253, misses low by 0.0047 (V4)")
    # label ranges as bars on bottom
    ax.hlines(0.43, 1.0, 15.0, color=BLUE, lw=5, alpha=0.5); ax.text(1.0, 0.445, "haloperidol label 1.0–15.0 mg", fontsize=8.5, color=BLUE)
    ax.hlines(0.39, 10.0, 20.0, color=ORANGE, lw=5, alpha=0.6); ax.text(10.0, 0.405, "olanzapine label 10.0–20.0 mg", fontsize=8.5, color="#8a5d00", ha="left")
    ax.set_xscale("log"); ax.set_xlim(0.9, 30); ax.set_ylim(0.33, 0.88)
    ax.set_xticks([1, 2, 5, 10, 20]); ax.set_xticklabels(["1", "2", "5", "10", "20"])
    ax.set_xlabel("Once-daily oral dose (mg/day, log)"); ax.set_ylabel("Steady-state mean striatal D2 occupancy")
    ax.legend(loc="upper center", fontsize=7.8, frameon=False, bbox_to_anchor=(0.5, -0.17))
    ax.set_title("A. Validated segment: dose to occupancy\n(sourced points only; no curve drawn)", loc="left", fontsize=10.5, fontweight="bold")
    # ---- B: haloperidol plasma -> occupancy (model relationship, fraction of Emax)
    ax = axs[1]
    C = np.logspace(-1, 2.3, 300)
    def hyp(c, ec): return c / (c + ec)
    ax.plot(C, hyp(C, 1.8849), color=BLUE, lw=2.4, label="Fitted EC50 1.8849 nM (V1)")
    ax.plot(C, hyp(C, 1.3569), color=GREY, lw=1.4, ls="--", label="Kapur 1997 EC50 1.3569 nM (V3)")
    ax.plot(C, hyp(C, 1.0642), color=GREY, lw=1.4, ls=":", label="Fitzgerald 2000 EC50 1.0642 nM (V3)")
    ax.set_xscale("log"); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Plasma haloperidol (nM, log)"); ax.set_ylabel("Occupancy as fraction of Emax\n(model relationship, C/(C+EC50))")
    ax.legend(loc="upper left", fontsize=7.5, frameon=False)
    ax.text(0.98, 0.03, "V1 held-out MAE 0.0351 occupancy units\n(split B, leave-one-study-out)\n\n"
            "Recorded failures:\nV2 free-basis (fraction 0.09): MAE 0.0620,\n  bias +0.0601, over-predicts (n=4)\n"
            "V3 literature EC50s: MAE 0.0939,\n  bias +0.0939, all 8 errors positive",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.8, color=DGREY,
            bbox=dict(fc="white", ec=VERM, lw=1, boxstyle="round,pad=0.35"))
    ax.set_title("B. Haloperidol plasma to D2 occupancy", loc="left", fontsize=10.5, fontweight="bold")
    # ---- C: clozapine falsification (V11): EC50 950 ng/mL, Emax 1.0
    ax = axs[2]
    Cc = np.linspace(0, 3800, 400)
    ax.plot(Cc, Cc / (Cc + 950.0), color=VERM, lw=2.4, label="Model, EC50 950 ng/mL, Emax 1.0 (V11)")
    ax.axvspan(350, 600, color=GREEN, alpha=0.25, label="AGNP therapeutic range 350–600 ng/mL")
    ax.plot([1764, 3368], [0.65, 0.78], "o", color=BLACK, ms=7, zorder=5)
    ax.annotate("65% needs\n1764 ng/mL", (1764, 0.65), xytext=(2000, 0.45), fontsize=9, arrowprops=dict(arrowstyle="-", color=GREY))
    ax.annotate("78% needs\n3368 ng/mL", (3368, 0.78), xytext=(2900, 0.55), fontsize=9, arrowprops=dict(arrowstyle="-", color=GREY))
    ax.hlines(0.65, 0, 1764, color=GREY, lw=0.8, ls=":")
    ax.annotate("", xy=(600, 0.32), xytext=(1764, 0.32), arrowprops=dict(arrowstyle="<->", color=BLACK))
    ax.text(1400, 0.255, "2.94× above range top", ha="center", fontsize=9)
    ax.text(0.97, 0.02, "Across the effective range the model\npredicts only 27–39% occupancy (V11)\n"
            "Occupancy-threshold-as-sole-mediator\nfalsified for clozapine", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6,
            color=DGREY, bbox=dict(fc="white", ec=VERM, lw=1, boxstyle="round,pad=0.35"))
    ax.set_xlim(0, 3800); ax.set_ylim(0, 1.0)
    ax.set_xlabel("Plasma clozapine (ng/mL)"); ax.set_ylabel("Striatal D2 occupancy (model)")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.set_title("C. Recorded failure: clozapine threshold", loc="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout(w_pad=2.2)
    save(fig, "F3-validated-segment")


# ---------------------------------------------------------------- F4
def fig4():
    import numpy as np
    bands = json.load(open(os.path.join(ROOT, "src/neurocascade/benchmark/conformal_bands.json")))["quantities"]
    fig = plt.figure(figsize=(13.5, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.42, wspace=0.28)
    # ---- A: fold-band half-widths (V20)
    ax = fig.add_subplot(gs[0, 0])
    qs = [("human_cl_ivive", "Clearance, in-vitro\nto in-vivo (n=15)"),
          ("human_cl_v2_train_mean", "Clearance, train-mean\nfallback (n=109)"),
          ("human_vss_v2_train_mean", "Vss, train-mean\nfallback (n=107)")]
    xs = np.arange(len(qs)); bw = 0.36
    for k, (key, lab) in enumerate(qs):
        fb = bands[key]["fold_bands"]
        b80 = fb["0.80"]; b95 = fb["0.95"]
        ax.bar(k - bw / 2, b80, bw, color=BLUE, label="80% band" if k == 0 else None)
        ax.text(k - bw / 2, b80 * 1.06, f"×÷{b80:.2f}", ha="center", fontsize=9)
        if b95 is None:
            ax.bar(k + bw / 2, 40, bw, fc="white", ec=VERM, hatch="///", lw=1.2)
            ax.annotate("", xy=(k + bw / 2, 52), xytext=(k + bw / 2, 38), arrowprops=dict(arrowstyle="-|>", color=VERM, lw=1.6))
            ax.text(k + bw / 2, 60, "unbounded\n(n=15 < 19)", ha="center", fontsize=9, color=VERM, fontweight="bold")
        else:
            ax.bar(k + bw / 2, b95, bw, color=ORANGE, label="95% band" if k == 1 else None)
            ax.text(k + bw / 2, b95 * 1.06, f"×÷{b95:.2f}", ha="center", fontsize=9)
    ax.axhline(1, color=BLACK, lw=0.8)
    ax.set_yscale("log"); ax.set_ylim(1, 110)
    ax.set_yticks([1, 2, 5, 10, 20, 50]); ax.set_yticklabels(["1", "2", "5", "10", "20", "50"])
    ax.set_xticks(xs); ax.set_xticklabels([q[1] for q in qs], fontsize=9.5)
    ax.set_ylabel("Multiplicative band half-width (fold)")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("A. Split-conformal fold bands (row V20)", loc="left", fontsize=10.5, fontweight="bold")
    # ---- B: held-out clearance fold errors vs the 7.55x band (V22d)
    ax = fig.add_subplot(gs[0, 1])
    ho = [("Alprazolam", 2.96), ("Diazepam", 4.51), ("Imipramine", 11.9)]
    for i, (d, v) in enumerate(ho):
        ax.plot([v], [i], "o", color=BLUE if v <= 7.547 else VERM, ms=9, zorder=3)
        ax.text(v * 1.12, i, f"×{v}", va="center", fontsize=9.5)
    ax.axvline(7.55, color=BLUE, lw=1.6, ls="--")
    ax.text(7.55 * 1.04, 2.62, "80% band ×÷7.55", color=BLUE, fontsize=9, va="top")
    ax.axvline(5.41, color=GREY, lw=1.2, ls="-.")
    ax.text(5.41 * 0.96, -0.55, "held-out GMFE 5.41", color=DGREY, fontsize=9, ha="right", va="center")
    ax.axvline(3.09, color=GREEN, lw=1.2, ls=":")
    ax.text(3.09 * 0.96, 2.45, "train GMFE 3.09", color="#00704f", fontsize=9, ha="right", va="center")
    ax.set_xscale("log"); ax.set_xlim(2, 25); ax.set_ylim(-0.8, 2.8)
    ax.set_xticks([2, 3, 5, 10, 20]); ax.set_xticklabels(["2", "3", "5", "10", "20"]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(range(3)); ax.set_yticklabels([h[0] for h in ho]); ax.invert_yaxis() if False else None
    ax.set_xlabel("Held-out clearance fold error (in-vitro to in-vivo arm)")
    ax.text(0.98, 0.45, "80% band covers 2/3; 95% band unbounded 3/3\nn=3, retrospective; too small to say whether\nheld-out is worse than train (row V22d)",
            transform=ax.transAxes, ha="right", va="center", fontsize=8.5, color=DGREY, bbox=dict(fc="white", ec=GREY, boxstyle="round,pad=0.3"))
    ax.set_title("B. Held-out clearance errors (row V22d)", loc="left", fontsize=10.5, fontweight="bold")
    # ---- C: coverage-at-nominal table (V20 / conformal_bands.json lodo_coverage)
    ax = fig.add_subplot(gs[1, :]); ax.axis("off")
    names = {"human_cl_ivive": "Clearance, in-vitro to in-vivo", "human_cl_v2_train_mean": "Clearance, train-mean",
             "human_vss_v2_train_mean": "Vss, train-mean", "effect_probability:eps": "Effect set: EPS",
             "effect_probability:sedation": "Effect set: sedation", "effect_probability:weight_gain": "Effect set: weight gain",
             "effect_probability:sexual_dysfunction": "Effect set: sexual dysfunction",
             "effect_probability:anticholinergic": "Effect set: anticholinergic*",
             "effect_probability:orthostasis": "Effect set: orthostasis*", "effect_probability:seizure": "Effect set: seizure*"}
    rows = []
    for k, nm in names.items():
        c = bands[k]["lodo_coverage"]
        def cell(l):
            d = c[l]; s = f"{d['covered']}/{d['n']} ({100 * d['covered'] / d['n']:.1f}%)"
            return s + ("  95% band unbounded" if d.get("n_unbounded") else "")
        rows.append([nm, cell("0.80"), cell("0.95")])
    tb = ax.table(cellText=rows, colLabels=["Quantity (leave-one-drug-out jackknife)", "Covered at nominal 80%", "Covered at nominal 95%"],
                  loc="upper center", cellLoc="left", colWidths=[0.36, 0.26, 0.34])
    tb.auto_set_font_size(False); tb.set_fontsize(9.2); tb.scale(1, 1.32)
    for (r, c_), cell_ in tb.get_celld().items():
        cell_.set_edgecolor("#bbbbbb")
        if r == 0: cell_.set_facecolor(LGREY); cell_.set_text_props(fontweight="bold")
        if r == 1 and c_ == 2: cell_.set_facecolor("#f8dccd")
    ax.set_title("C. Coverage at nominal rates (row V20). *Underpowered. Percentages computed from the recorded covered/n counts.\n"
                 "Held-out coverage of the frozen bands: host-pending (rows V20, V21h)", loc="left", fontsize=10, fontweight="bold")
    fig.suptitle("A clearance prediction is trustworthy to within ×÷7.55 at 80% confidence; the 95% band cannot be closed with fewer than 19 calibration drugs",
                 fontsize=11, x=0.02, ha="left", y=0.995)
    save(fig, "F4-conformal-bands")


# ---------------------------------------------------------------- T1
T1_ROWS = [
    ("V11",
     "Plasma clozapine to striatal D2 occupancy; Gründer 2006 putamen EC50 950 ng/mL, nothing fitted on clozapine, no PK model. "
     "Pre-registered falsification (P22.4): the model's 65% occupancy plasma concentration vs the clinically effective range "
     "(AGNP consensus, Hiemke 2018, 350–600 ng/mL).",
     "65% needs 1764 ng/mL (78% needs 3368), 2.94× above the top of the range 350–600 ng/mL; across the effective range the model "
     "predicts only 27–39% striatal occupancy. Same-tracer (raclopride) candidates only (P22.5): Uchida free-Emax cannot reach 65%; "
     "Uchida Emax-fixed needs 897 ng/mL, 1.50× the range top.",
     "Outcome A: anomaly reproduced. Occupancy-threshold-as-sole-mediator is falsified for clozapine. Dose-domain D65 is pk-refused, "
     "so the test was run in the concentration domain (logged deviation)."),
    ("V18",
     "Human Ki-panel exposure index to binary clinical-effect labels, one L2-regularised logistic model per effect. "
     "Train-only leave-one-drug-out, features standardised inside each fold; L2 strength fixed at the pre-declared 1.0.",
     "First committed table reported AUROC 0.000 for every effect and is withdrawn: L2 applied to raw occupancy indices left a collapsed "
     "fold-intercept-only model; in-sample AUROC was 0.755. Standardised refit, train LOO: EPS 0.565, sedation 0.500, "
     "weight gain 0.497, sexual dysfunction 0.542.",
     "Negative and inconclusive; no headline claim. Train LOO is at or below chance for every well-populated effect. "
     "The zeros were a collapsed fit, not an inversion."),
]


def table1():
    md = ["| Row | What was tested | Result | Outcome / reading |", "|---|---|---|---|"]
    for r in T1_ROWS:
        md.append("| " + " | ".join(c.replace("|", "/") for c in r) + " |")
    md.append("")
    md.append("Source: docs/validation-ledger.md, rows V11 and V18 (cells condensed; no number changed).")
    open(os.path.join(OUT, "T1-ledger-excerpt.md"), "w").write("\n".join(md) + "\n")
    widths = [5, 30, 36, 28]
    fig, ax = plt.subplots(figsize=(13, 6.2)); ax.axis("off")
    cells = [[textwrap.fill(c, w * 1.55 // 1 if False else int(w * 1.45)) for c, w in zip(r, widths)] for r in T1_ROWS]
    tb = ax.table(cellText=cells, colLabels=["Row", "What was tested", "Result", "Outcome / reading"], loc="center",
                  cellLoc="left", colWidths=[0.05, 0.30, 0.37, 0.28])
    tb.auto_set_font_size(False); tb.set_fontsize(8.6)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#999999")
        if r == 0:
            cell.set_facecolor(LGREY); cell.set_text_props(fontweight="bold"); cell.set_height(0.06)
        else:
            cell.set_height(0.42); cell.PAD = 0.02
            if c == 0: cell.set_text_props(fontweight="bold")
    ax.set_title("Table T1. Validation-ledger excerpt: a falsified hypothesis (V11) and a withdrawn leak with its correction (V18)",
                 loc="left", fontsize=10.5, fontweight="bold")
    save(fig, "T1-ledger-excerpt")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); table1()
    print("wrote figures to", OUT)
