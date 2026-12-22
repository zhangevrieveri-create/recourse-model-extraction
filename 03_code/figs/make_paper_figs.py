"""( , dusk_rose). CSV, . 
 : python make_paper_figs.py <results > < >
 ( ): 
 ( ) dusty rose #A96F80, , -- 
 ( ) deep purple #655675, , 
 mid purple #9382A3, , 
 light purple #C0B3CD, , 
 ( ) soft rose #CF9CAA, 
 sage green #A7B6A1
 ,"""
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

RES, OUT = Path(sys.argv[1]), Path(sys.argv[2])
try: from audit_panel_alignment import require_matplotlib_panel_alignment   # optional layout check; the figures do not depend on it
except ImportError: require_matplotlib_panel_alignment = lambda *a, **k: None

OUT.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
    "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "legend.fontsize": 6.8,
    "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "legend.frameon": False, "mathtext.default": "regular",
})
MM = 1 / 25.4
INK, GREY, GRID = "#2B2B2B", "#7A7A7A", "#E6E6E6"
C = dict(AIRY="#A96F80", HALFN="#655675", UNIF="#9382A3", EXPO="#C0B3CD", GAUSS10="#CF9CAA", ISO="#A7B6A1", LABEL="#4A4A4A")
STY = dict(
    AIRY=dict(color=C["AIRY"], lw=1.8, ls="-", marker="o", ms=3.4, zorder=5),
    HALFN=dict(color=C["HALFN"], lw=1.1, ls="-", marker="s", ms=2.8, zorder=4),
    UNIF=dict(color=C["UNIF"], lw=1.1, ls=(0, (4, 1.6)), marker="^", ms=3.0, zorder=3),
    EXPO=dict(color=C["EXPO"], lw=1.3, ls=(0, (1, 1.2)), marker="D", ms=2.6, mec=C["UNIF"], mew=0.5, zorder=3),
    GAUSS10=dict(color=C["GAUSS10"], lw=1.0, ls=(0, (3, 1.5)), marker="v", ms=2.6, zorder=2),
    ISO=dict(color=C["ISO"], lw=1.1, ls="-", marker="P", ms=2.8, zorder=2),
    LABEL=dict(color=C["LABEL"], lw=1.1, ls=(0, (4, 1.6)), marker="s", ms=2.6, mfc="white", zorder=4),
)
NAME = dict(AIRY="One-sided Airy (ours)", HALFN="Resample until approved", UNIF="Uniform", EXPO="Exponential",
            GAUSS10="Gaussian buffer, 10% rejected", ISO="Isotropic Gaussian", LABEL="Decisions only, no recourse")


def panel_label(ax, s):
    ax.text(-0.02, 1.06, s, transform=ax.transAxes, fontsize=8.5, fontweight="bold", ha="right", va="bottom", color=INK)


def ratio_axis(ax):
    """: 1-2-5 , , 6×10^0 ."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=12))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def count_axis(ax, ticks):
    """, : , (10,000), ."""
    ax.set_xscale("log"); ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v)):,}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def soft_grid(ax):
    ax.grid(True, which="major", color=GRID, lw=0.4, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=str(OUT / f"{name}.alignment.json"), tolerance_pt=1.5,
                                       gutter_tolerance_pt=1.5, strict=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", name)


def best_rmse(df, keys):
    """Replication helper script."""
    return df.sort_values("rmse_c").groupby(keys, as_index=False).first()


# ----------------------------------------------------------------
SIM = RES / "sim" / "summary"
th = best_rmse(pd.read_csv(SIM / "theory_ratio.csv"), ["scenario", "mech", "cbar", "K"])
adv = pd.read_csv(SIM / "advantage.csv")
exp4 = pd.read_csv(SIM / "exp4_summary.csv")
hon = pd.read_csv(SIM / "honest.csv")
DIMS = [("S1_d4", "d = 4"), ("S1_d8", "d = 8"), ("S1_d20", "d = 20")]
KT = [10, 100, 1000, 10000]


def fig_sim_error():
    cb = 0.2
    fig, axes = plt.subplots(1, 3, figsize=(180 * MM, 60 * MM), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.17, top=0.80, wspace=0.10)
    for ax, (sc, ttl), lab in zip(axes, DIMS, "abc"):
        d = th[(th.scenario == sc) & (th.cbar == cb)]
        ks = np.array(sorted(d.K.unique()), float)
        ax.plot(ks, 0.3634 * cb / np.sqrt(ks), color=INK, lw=0.7, ls=(0, (5, 2)), zorder=1,
                label="Theory for ours (constant 0.363)")
        for m in ("EXPO", "UNIF", "HALFN", "AIRY"):
            x = d[d.mech == m].sort_values("K")
            ax.plot(x.K, x.rmse_c, label=NAME[m], **STY[m])
        count_axis(ax, KT); ax.set_yscale("log")
        ax.set_title(ttl, pad=3); ax.set_xlabel(r"Recourses collected by the intermediary, $K$")
        soft_grid(ax); panel_label(ax, lab)
    axes[0].set_ylabel("Intermediary's RMSE of the\nboundary position")
    a0 = axes[0]
    a0.text(2600, 2.6e-3, "slope −1/2", fontsize=6.3, color=C["AIRY"], ha="center", va="bottom", rotation=-19, rotation_mode="anchor")
    a0.text(900, 2.3e-4, "slope −1", fontsize=6.3, color=C["HALFN"], ha="center", va="top", rotation=-35, rotation_mode="anchor")
    h, l = axes[0].get_legend_handles_labels()
    order = [4, 3, 2, 1, 0]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", ncol=5, bbox_to_anchor=(0.535, 1.0),
               handlelength=2.6, columnspacing=1.4)
    save(fig, "fig_sim_error_vs_K")


def fig_sim_advantage():
    fig, axes = plt.subplots(2, 3, figsize=(180 * MM, 104 * MM), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.10, top=0.885, wspace=0.10, hspace=0.16)
    rows = [("reject_ratio", "Rejection rate of applicants the\nintermediary coaches, ours ÷ rule"),
            ("err_ratio", "Intermediary's RMSE,\nours ÷ rule")]
    for r, (col, yl) in enumerate(rows):
        for cidx, (sc, ttl) in enumerate(DIMS):
            ax = axes[r, cidx]
            ax.axhline(1.0, color=GREY, lw=0.7, zorder=1)
            for m in ("EXPO", "UNIF", "HALFN"):
                d = adv[(adv.scenario == sc) & (adv.other == m)]
                band = d.groupby("K")[col].agg(["min", "max"]).reset_index()
                ax.fill_between(band.K, band["min"], band["max"], color=STY[m]["color"], alpha=0.22, lw=0, zorder=2)
                x = d[d.cbar == 0.2].sort_values("K")
                ax.plot(x.K, x[col], label="vs. " + NAME[m].lower(), **STY[m])
            count_axis(ax, KT); ratio_axis(ax); soft_grid(ax)
            if r == 0:
                ax.set_title(ttl, pad=3)
            else:
                ax.set_xlabel(r"Recourses collected by the intermediary, $K$")
            panel_label(ax, "abcdef"[3 * r + cidx])
        axes[r, 0].set_ylabel(yl)
    axes[0, 0].text(11, 1.06, "ours better ↑", fontsize=6.3, color=GREY, ha="left", va="bottom")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=3, bbox_to_anchor=(0.54, 1.0), handlelength=2.6, columnspacing=1.6)
    save(fig, "fig_sim_advantage")


def fig_sim_rec_vs_label():
    fig, axes = plt.subplots(1, 2, figsize=(120 * MM, 58 * MM), sharey=True)
    fig.subplots_adjust(left=0.115, right=0.975, bottom=0.18, top=0.76, wspace=0.14)
    e = exp4[(exp4.scenario == "S1_d8") & (exp4.N >= 60)]
    lab = e[e.method == "LABEL"].groupby("N", as_index=False).fidelity.mean()
    for ax, cb, pl in zip(axes, (0.2, 0.8), "ab"):
        ax.plot(lab.N, 1 - lab.fidelity, label=NAME["LABEL"], **STY["LABEL"])
        for m in ("GAUSS10", "HALFN", "AIRY"):
            x = e[(e.method == "REC") & (e.mech == m) & np.isclose(e.cbar, cb)].sort_values("N")
            ax.plot(x.N, 1 - x.fidelity, label="Recourse: " + NAME[m], **STY[m])
        count_axis(ax, [100, 1000, 6000]); ax.set_yscale("log"); soft_grid(ax)
        ax.set_title(rf"$\bar{{c}}$ = {cb}", pad=3); ax.set_xlabel(r"Applicants observed, $N$")
        panel_label(ax, pl)
    axes[0].set_ylabel("Disagreement between the\nintermediary's copy and the model")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend([h[i] for i in (3, 2, 1, 0)], [l[i] for i in (3, 2, 1, 0)], loc="upper center", ncol=2,
               bbox_to_anchor=(0.55, 1.0), handlelength=2.6, columnspacing=1.6)
    save(fig, "fig_sim_recourse_vs_decisions")


def fig_sim_cost():
    fig, axes = plt.subplots(1, 2, figsize=(120 * MM, 58 * MM))
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.18, top=0.76, wspace=0.24)
    for ax, (sc, ttl), pl in zip(axes, (("S1_d8", "All features actionable"), ("S3", "Five of eight features actionable")), "ab"):
        for m in ("ISO", "GAUSS10", "HALFN", "AIRY"):
            x = hon[(hon.scenario == sc) & (hon.mech == m) & np.isclose(hon.cbar, 0.2)].iloc[0]
            dist = [x[f"q{i}_dist_mean"] for i in range(1, 6)]
            cost = [x[f"q{i}_extra_mean"] for i in range(1, 6)]
            ax.plot(dist, cost, label=NAME[m], **STY[m])
        ax.set_ylim(0, None); soft_grid(ax); ax.set_title(ttl, pad=3)
        ax.set_xlabel("Distance to the boundary (quintile mean)"); panel_label(ax, pl)
    axes[0].set_ylabel("Extra cost of following\nthe release")
    axes[0].text(0.05, 0.07, "isotropic noise: half of the\napplicants are still rejected", transform=axes[0].transAxes,
                 fontsize=6.3, color="#7C8C76", ha="left", va="bottom")
    axes[0].text(0.97, 0.66, "the three release rules\ncoincide", transform=axes[0].transAxes,
                 fontsize=6.3, color=INK, ha="right", va="bottom")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.0), handlelength=2.6, columnspacing=1.6)
    save(fig, "fig_sim_extra_cost")


# ---------------------------------------------------------------- ( 10 , )
def fig_emp_pilot():
    P = RES / "emp" / "pilot"
    cb_ = pd.read_csv(P / "cell_best.csv"); ad = pd.read_csv(P / "advantage.csv")
    cb_ = cb_[cb_.feature_set == "A"]; ad = ad[ad.feature_set == "A"]
    KE = [100, 1000, 10000]
    fig, axes = plt.subplots(1, 2, figsize=(120 * MM, 60 * MM), sharey=True)
    fig.subplots_adjust(left=0.115, right=0.975, bottom=0.17, top=0.76, wspace=0.16)
    for ax, c, pl in zip(axes, (0.2, 0.8), "ab"):
        d = cb_[np.isclose(cb_.cbar, c)]
        for m in ("EXPO", "UNIF", "HALFN", "AIRY"):
            x = d[d.mech == m].sort_values("K")
            ax.plot(x.K, x.rmse, label=NAME[m], **STY[m])
        count_axis(ax, KE); ax.set_yscale("log"); soft_grid(ax)
        ax.set_title(rf"$\bar{{c}}$ = {c}", pad=3); ax.set_xlabel(r"Recourses collected by the intermediary, $K$")
        panel_label(ax, pl)
    axes[0].set_ylabel("Intermediary's RMSE of the\nboundary position")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.0), handlelength=2.6, columnspacing=1.6)
    save(fig, "fig_emp_pilot_error_vs_K")

    fig, axes = plt.subplots(2, 2, figsize=(120 * MM, 104 * MM), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.125, right=0.975, bottom=0.10, top=0.885, wspace=0.16, hspace=0.16)
    rows = [("reject_ratio", "Rejection rate of applicants the\nintermediary coaches, ours ÷ rule"),
            ("err_ratio", "Intermediary's RMSE,\nours ÷ rule")]
    for r, (col, yl) in enumerate(rows):
        for ci, c in enumerate((0.2, 0.8)):
            ax = axes[r, ci]
            ax.axhline(1.0, color=GREY, lw=0.7, zorder=1)
            for m in ("EXPO", "UNIF", "HALFN"):
                x = ad[(ad.control == m) & np.isclose(ad.cbar, c)].sort_values("K")
                ok = np.isfinite(x[col]) & (x[col] > 0)
                ax.plot(x.K[ok], x[col][ok], label="vs. " + NAME[m].lower(), **STY[m])
                for _, row in x[~ok].iterrows():            # 0: ,
                    prev = x[ok & (x.K < row.K)].tail(1)
                    if len(prev):
                        y0 = float(prev[col].iloc[0])
                        ax.annotate("", xy=(row.K, y0 * 3.2), xytext=(float(prev.K.iloc[0]), y0),
                                    arrowprops=dict(arrowstyle="-|>", color=STY[m]["color"], lw=1.1, mutation_scale=7),
                                    zorder=3)
            count_axis(ax, KE); ratio_axis(ax); soft_grid(ax)
            if r == 0:
                ax.set_title(rf"$\bar{{c}}$ = {c}", pad=3)
            else:
                ax.set_xlabel(r"Recourses collected by the intermediary, $K$")
            panel_label(ax, "abcd"[2 * r + ci])
        axes[r, 0].set_ylabel(yl)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.0), handlelength=2.6, columnspacing=1.4)
    save(fig, "fig_emp_pilot_advantage")


# ---------------------------------------------------------------- ( , ; 20 × 10 )
def fig_emp():
    E = RES / "emp" / "summary"
    cb_ = pd.read_csv(E / "cell_best.csv"); ad = pd.read_csv(E / "advantage.csv")
    hs = pd.read_csv(E / "honest_summary.csv"); hg = pd.read_csv(E / "honest_groups.csv")
    cb_ = cb_[(cb_.feature_set == "A") & (cb_.model == "lin")]
    ad = ad[(ad.feature_set == "A") & (ad.model == "lin")]
    hs = hs[(hs.feature_set == "A") & (hs.model == "lin")]
    hg = hg[(hg.feature_set == "A") & (hg.model == "lin")]
    KE = [100, 1000, 10000]

    def with_tail(ax, x, y, sty, label=None):
        """K ≤ 3000 ; K = 10000 ( ), ."""
        x = np.asarray(x, float); y = np.asarray(y, float)
        m = x <= 3000
        ax.plot(x[m], y[m], label=label, **sty)
        if (~m).any():
            t = dict(sty); t.update(lw=sty["lw"] * 0.55, mfc="white", mew=0.9, mec=sty["color"], zorder=sty["zorder"] - 0.5)
            ax.plot(x[-2:], y[-2:], **{**t, "marker": ""})
            ax.plot(x[~m], y[~m], **{**t, "ls": ""})

    # :
    fig, axes = plt.subplots(1, 2, figsize=(120 * MM, 60 * MM), sharey=True)
    fig.subplots_adjust(left=0.115, right=0.975, bottom=0.17, top=0.76, wspace=0.16)
    for ax, c, pl in zip(axes, (0.2, 0.8), "ab"):
        d = cb_[np.isclose(cb_.cbar, c)]
        for m in ("EXPO", "UNIF", "HALFN", "AIRY"):
            x = d[d.mech == m].sort_values("K")
            with_tail(ax, x.K, x.err, STY[m], NAME[m])
        count_axis(ax, [30, 100, 1000, 10000]); ax.set_yscale("log"); soft_grid(ax)
        ax.set_title(rf"$\bar{{c}}$ = {c}", pad=3); ax.set_xlabel(r"Recourses collected by the intermediary, $K$")
        panel_label(ax, pl)
    axes[0].set_ylabel("Intermediary's RMSE of the\nboundary position")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.0), handlelength=2.6, columnspacing=1.6)
    save(fig, "fig_emp_error_vs_K")

    # : ( c̄ = 0.2, c̄ )
    fig, axes = plt.subplots(1, 3, figsize=(180 * MM, 62 * MM))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.17, top=0.80, wspace=0.42)
    for ax, (col, yl), pl in zip(axes[:2], (("reject_ratio", "Rejection rate of applicants the\nintermediary coaches, ours ÷ rule"),
                                            ("err_ratio", "Intermediary's RMSE,\nours ÷ rule")), "ab"):
        ax.axhline(1.0, color=GREY, lw=0.7, zorder=1)
        for m in ("EXPO", "UNIF", "HALFN"):
            d = ad[ad.control == m]
            band = d.groupby("K")[col].agg(["min", "max"]).reset_index()
            ax.fill_between(band.K, band["min"], band["max"], color=STY[m]["color"], alpha=0.22, lw=0, zorder=2)
            x = d[np.isclose(d.cbar, 0.2)].sort_values("K")
            with_tail(ax, x.K, x[col], STY[m], "vs. " + NAME[m].lower())
        count_axis(ax, [30, 100, 1000, 10000]); ratio_axis(ax); soft_grid(ax)
        ax.set_xlabel(r"Recourses collected by the intermediary, $K$"); ax.set_ylabel(yl); panel_label(ax, pl)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=3, bbox_to_anchor=(0.37, 1.0), handlelength=2.6, columnspacing=1.4)
    # c: ( , c̄ = 0.2). N = 20, 60 ( 100%, 55%), N = 200
    ax = axes[2]
    e4f = RES / "emp_supp" / "summary" / "exp4_allN.csv"      # 2026-12-07 : N 12,000 17,000;
    e4 = pd.read_csv(e4f if e4f.exists() else E / "exp4_summary.csv")
    e4 = e4[(e4.feature_set == "A") & (e4.model == "lin") & (e4.N >= 200)]
    lab = e4[e4.method == "LABEL"].sort_values("N")
    ax.plot(lab.N, 1 - lab.fidelity, label="Decisions only", **STY["LABEL"])
    short_c = dict(GAUSS10="Recourse, Gaussian buffer", HALFN="Recourse, resample until approved", AIRY="Recourse, ours")
    for m in ("GAUSS10", "HALFN", "AIRY"):
        x = e4[(e4.method == "REC") & (e4.mech == m) & np.isclose(e4.cbar, 0.2)].sort_values("N")
        ax.plot(x.N, 1 - x.fidelity, label=short_c[m], **STY[m])
    count_axis(ax, [200, 2000, 17000] if e4.N.max() > 6000 else [200, 1000, 6000]); ax.set_yscale("log"); soft_grid(ax)
    ax.set_ylim(None, 0.9 if e4.N.max() > 6000 else 0.25)      # , , N = 200
    ax.set_xlabel(r"Applicants observed, $N$")
    ax.set_ylabel("Disagreement between the\nintermediary's copy and the model")
    h3, l3 = ax.get_legend_handles_labels()
    ax.legend([h3[i] for i in (3, 2, 1, 0)], [l3[i] for i in (3, 2, 1, 0)], loc="upper right", handlelength=2.4,
              fontsize=6.0, borderaxespad=0.2)
    panel_label(ax, "c")
    save(fig, "fig_emp_advantage")

    # :
    fig, axes = plt.subplots(1, 2, figsize=(150 * MM, 60 * MM), gridspec_kw=dict(width_ratios=[1, 1]))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.27, top=0.90, wspace=0.95)
    ax = axes[0]
    shades = {0.1: C["GAUSS10"], 0.2: C["AIRY"], 0.4: C["UNIF"], 0.8: C["HALFN"]}
    for c in (0.8, 0.4, 0.2, 0.1):
        x = hs[(hs.mech == "AIRY") & np.isclose(hs.cbar, c)].iloc[0]
        dist = [x[f"q{i}_dist"] for i in range(1, 6)]; cost = [x[f"q{i}_extra"] for i in range(1, 6)]
        ax.plot(dist, cost, color=shades[c], lw=1.8 if c == 0.2 else 1.1, marker="o", ms=3.2 if c == 0.2 else 2.6,
                zorder=5 if c == 0.2 else 3)
        ax.text(dist[-1] + 0.08, cost[-1], rf"$\bar{{c}}$ = {c}", fontsize=6.5, color=shades[c], va="center", ha="left")
    ax.set_yscale("log"); ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=12))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0, 4.6); soft_grid(ax)
    ax.set_xlabel("Distance to the boundary (quintile mean)"); ax.set_ylabel("Extra cost of following\nthe release")
    panel_label(ax, "a")
    ax = axes[1]
    rows = [("sex", "Women − men"), ("edu_grad", "Graduate − university"), ("edu_hs", "High school or other − university"),
            ("age", "Older − younger half"), ("ageq", "Oldest − youngest quartile")]
    allg = pd.read_csv(E / "honest_groups.csv")
    allg = allg[(allg.feature_set == "A") & (allg.mech == "AIRY") & np.isclose(allg.cbar, 0.2) & (allg.metric == "extra")]
    lenders = [("lin", 0, "Logistic regression", dict(marker="o", ms=4.2, color=C["AIRY"], mfc=C["AIRY"])),
               ("net", 1, "Neural network", dict(marker="s", ms=3.6, color=C["AIRY"], mfc="white")),
               ("tree", 1, "Gradient-boosted trees", dict(marker="^", ms=4.0, color=C["GAUSS10"], mfc=C["GAUSS10"]))]
    ax.axvline(0, color=GREY, lw=0.7, zorder=1)
    for j, (mdl, ver, lab, mk) in enumerate(lenders):
        g = allg[(allg.model == mdl) & (allg.verified == ver)].set_index("key")
        for i, (k, _) in enumerate(rows):
            if k not in g.index:
                continue
            r = g.loc[k]; y = len(rows) - 1 - i + (0.24 - 0.24 * j)
            ax.plot([r.lo, r.hi], [y, y], color=mk["color"], lw=1.3, solid_capstyle="butt", zorder=3)
            ax.plot([r["diff"]], [y], ls="", zorder=4, mew=0.9, mec=mk["color"],
                    label=lab if i == 0 else None, **{kk: v for kk, v in mk.items() if kk != "color"}, color=mk["color"])
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([lab for _, lab in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.4); ax.tick_params(axis="y", length=0)
    ax.grid(True, axis="x", color=GRID, lw=0.4, zorder=0); ax.set_axisbelow(True)
    ax.set_xlabel(r"Difference in extra cost ($\bar{c}$ = 0.2), with 95% interval"); panel_label(ax, "b")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, -0.24), ncol=3, handlelength=1.2, handletextpad=0.4, columnspacing=1.1)
    save(fig, "fig_emp_who_pays")



def fig_emp_nonlinear():
    """, : (c̄ = 0.2)."""
    E = RES / "emp" / "summary"
    hs = pd.read_csv(E / "honest_summary.csv")
    hs = hs[(hs.feature_set == "A") & np.isclose(hs.cbar, 0.2)]
    mechs = ["AIRY", "HALFN", "UNIF", "EXPO"]
    short = {"AIRY": "Ours", "HALFN": "Resample", "UNIF": "Uniform", "EXPO": "Exponential"}
    cols = [("valid_all", "Approved without\nverification"), ("ver_tries_mean", "Draws per released\nrecourse"),
            ("ver_extra_all", "Extra cost after\nverification")]
    models = [("net", "Neural network"), ("tree", "Gradient-boosted\ntrees")]
    fig, axes = plt.subplots(2, 3, figsize=(180 * MM, 92 * MM))
    fig.subplots_adjust(left=0.115, right=0.99, bottom=0.14, top=0.90, wspace=0.42, hspace=0.62)
    for r, (mdl, mlab) in enumerate(models):
        d = hs[hs.model == mdl].set_index("mech")
        for c, (col, ttl) in enumerate(cols):
            ax = axes[r, c]
            vals = [float(d.loc[m, col]) for m in mechs]
            for x, (m, v) in enumerate(zip(mechs, vals)):
                st = STY[m]
                ax.plot([x], [v], ls="", marker=st["marker"], ms=st["ms"] + 2.2, color=st["color"],
                        mec=st.get("mec", st["color"]), mew=0.6, zorder=3)
            lo, hi = min(vals), max(vals); pad = 0.25 * (hi - lo + 1e-9)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xticks(range(len(mechs)))
            ax.set_xticklabels([short[m] for m in mechs], rotation=30, ha="right", rotation_mode="anchor")
            ax.set_xlim(-0.6, len(mechs) - 0.4)
            ax.grid(True, axis="y", color=GRID, lw=0.4, zorder=0); ax.set_axisbelow(True)
            if r == 0:
                ax.set_title(ttl, pad=4)
            if c == 0:
                ax.set_ylabel(mlab)
            panel_label(ax, "abcdef"[3 * r + c])
    save(fig, "fig_emp_nonlinear_verification")


if __name__ == "__main__":
    fig_sim_error(); fig_sim_advantage(); fig_sim_rec_vs_label(); fig_sim_cost(); fig_emp(); fig_emp_nonlinear()
