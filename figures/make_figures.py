"""Build all manuscript figures from results/*.csv and runs/*/monitor.csv.

    python -m figures.timecourses      # once, after training
    python -m figures.make_figures

Writes figures/Fig1-3 and FigS1-S2 as PDF (vector) and 600-dpi TIFF.
Uncertainty: trained policies show mean and 95% CI across independent training
seeds (n = 10, or 5 in the sensitivity analysis). Textbook and random baselines
involve no training; they show mean and 95% CI across evaluation episodes.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy import stats

from lymphrl.env import load_config

OUT = Path("figures")
(OUT / "preview").mkdir(exist_ok=True)
CFG = load_config("config.yaml")

# reference palette, light mode: first three categorical slots (validated all-pairs)
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8984"
GRID = "#e6e5e1"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

POLICY_STYLE = {
    "ppo_control": ("Learned (PPO)", C1),
    "textbook": ("Textbook rules", C2),
    "random": ("Random", C3),
}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
})


# ------------------------------------------------------------------ helpers
def ci95(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


def style(ax, ygrid=True):
    if ygrid:
        ax.yaxis.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)


def panel(ax, letter, title=""):
    ax.set_title(title, pad=4)
    ax.text(-0.22, 1.08, letter, transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="bottom", ha="left", color=INK)


def end_label(ax, x, y, text, color):
    """Direct label at a line end, in ink with a colour key mark."""
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center",
                fontsize=6.3, color=INK)
    ax.plot([x], [y], marker="o", ms=3, color=color, clip_on=False, zorder=5)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.tiff", bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(OUT / "preview" / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def seed_means(df, metric, **sel):
    d = df
    for k, v in sel.items():
        d = d[d[k] == v]
    return d.groupby("seed")[metric].mean()


def timecourse_band(ax, tc, policy, scenario, col, color, label=None, log=False, ls="-"):
    d = tc[(tc.policy == policy) & (tc.scenario == scenario)]
    piv = d.pivot_table(index="day", columns="seed", values=col)
    if piv.shape[1] > 1:
        m = piv.mean(axis=1)
        h = stats.t.ppf(0.975, piv.shape[1] - 1) * piv.std(axis=1, ddof=1) / np.sqrt(piv.shape[1])
        lo, hi = m - h, m + h
        if log:
            lo = lo.clip(lower=m * 0.5)
        ax.fill_between(m.index, lo, hi, color=color, alpha=0.18, linewidth=0)
    else:
        m = piv.iloc[:, 0]
    ax.plot(m.index, m.values, color=color, lw=1.4, ls=ls, label=label)
    return m


def dot_summary(ax, x, values_by_seed=None, episode_values=None, color=C1, jitter=0.12, rng=None):
    """Seed dots + mean and 95% CI (trained), or mean and 95% CI over episodes (baselines)."""
    if values_by_seed is not None:
        v = np.asarray(values_by_seed, dtype=float)
        rng = rng or np.random.default_rng(0)
        ax.scatter(x + rng.uniform(-jitter, jitter, len(v)), v, s=9, color=color, alpha=0.55,
                   linewidths=0, zorder=3)
        m, lo, hi = ci95(v)
        x = x + 0.28  # summary beside the seed dots
    else:
        m, lo, hi = ci95(episode_values)
    ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="o", ms=4, color=color,
                mec="white", mew=0.8, elinewidth=1.2, capsize=0, zorder=4)
    return m


# ------------------------------------------------------------------ data
def load():
    metrics = pd.read_csv("results/metrics.csv")
    tc = pd.read_csv("results/timecourses.csv")
    fty = pd.read_csv("results/sensitivity_fty.csv")
    sens = pd.read_csv("results/sensitivity_params.csv")
    return metrics, tc, fty, sens


def learning_curves(condition, n_bins=60):
    steps_per_row = CFG["time"]["episode_days"] * 24 // CFG["time"]["dt_hours"]
    curves = {}
    for seed_dir in sorted(Path("runs", condition).glob("seed_*")):
        # the repository ships gzipped logs; a fresh training run writes plain monitor.csv
        path = next((p for p in (seed_dir / "monitor.csv", seed_dir / "monitor.csv.gz") if p.exists()), None)
        if path is None:
            continue
        m = pd.read_csv(path, skiprows=1)
        m["timesteps"] = (np.arange(len(m)) + 1) * steps_per_row
        m = m[m.r != 0]  # infected episodes only
        bins = np.linspace(0, m.timesteps.max(), n_bins + 1)
        g = m.groupby(pd.cut(m.timesteps, bins), observed=False).r.mean()
        curves[path.parent.name] = pd.Series(g.values, index=(bins[:-1] + bins[1:]) / 2)
    return pd.DataFrame(curves)


# =================================================================== Fig 1
def fig1():
    fig = plt.figure(figsize=(7.1, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.9, 1, 1], wspace=0.45)
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel(ax, "a", "Compartments and routes (imposed)")

    # boxes are wide enough for the longest label line to sit inside the rectangle
    BW, BH = 0.13, 0.095
    boxes = {"dLN": (0.14, 0.74, "Draining LN"), "oLN": (0.14, 0.26, "Other lymphoid\norgans"),
             "blood": (0.50, 0.50, "Blood\n(transit only)"), "tissue": (0.86, 0.50, "Infected\ntissue")}
    for key, (x, y, label) in boxes.items():
        ax.add_patch(FancyBboxPatch((x - BW, y - BH), 2 * BW, 2 * BH,
                                    boxstyle="round,pad=0.01,rounding_size=0.03",
                                    fc="#f4f3f0", ec=INK2, lw=0.7))
        ax.text(x, y, label, ha="center", va="center", fontsize=6.2, color=INK,
                linespacing=1.25)

    def arrow(p, q, rad, color=INK2):
        ax.add_patch(FancyArrowPatch(p, q, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                     mutation_scale=7, lw=0.9, color=color))

    def note(x, y, text, color=INK2):
        ax.text(x, y, text, fontsize=5.6, color=color, ha="center", va="center", linespacing=1.15)

    # egress (blue, the FTY720 target) and HEV entry (grey), drawn as separate arcs
    arrow((0.27, 0.78), (0.40, 0.605), -0.2, C1)
    arrow((0.27, 0.22), (0.40, 0.395), 0.2, C1)
    arrow((0.37, 0.56), (0.27, 0.70), 0.15)
    arrow((0.37, 0.44), (0.27, 0.30), -0.15)
    ax.set_ylim(-0.12, 1.0)
    note(0.33, 0.10, "grey: HEV entry (CCR7, CD62L): naive, CM only;\n10% of entries reach the draining LN")
    note(0.33, -0.04, "blue: egress (S1PR1), all phenotypes; blocked by FTY720", C1)
    arrow((0.63, 0.50), (0.73, 0.50), 0)
    note(0.68, 0.33, "extravasation\neffector, EM\n(CM if inflamed)")
    arrow((0.86, 0.615), (0.17, 0.845), 0.38)
    note(0.60, 0.955, "afferent lymph (effector, CM, EM)")

    # b: clonal burst and contraction (configured)
    ax = fig.add_subplot(gs[1])
    ex, ct = CFG["expansion"], CFG["contraction"]
    g = ex["fold"] ** (1 / ex["window_steps"])
    c = ct["memory_fraction"] ** (1 / ct["steps"])
    size = [1.0]
    for t in range(ex["window_steps"]):
        size.append(size[-1] * g)
    for t in range(4):
        size.append(size[-1])
    for t in range(ct["steps"]):
        size.append(size[-1] * c)
    days = np.arange(len(size)) * CFG["time"]["dt_hours"] / 24
    ax.plot(days, size, color=C1, lw=1.4)
    ax.set_yscale("log")
    ax.set_xlabel("Days after priming")
    ax.set_ylabel("Clone size (cells)")
    ax.annotate(f"{ex['fold']}-fold\nin {ex['window_steps'] * 6 // 24} days", (5, ex["fold"]),
                xytext=(1.0, 600), fontsize=6, color=INK)
    ax.annotate(f"{int((1 - ct['memory_fraction']) * 100)}% die over\n{ct['steps'] * 6 // 24} days after\nclearance",
                (7.5, 600), xytext=(5.3, 8), fontsize=6, color=INK)
    style(ax)
    panel(ax, "b", "Expansion (imposed)")

    # c: memory fate rule
    ax = fig.add_subplot(gs[2])
    mem = CFG["memory"]
    s = np.linspace(0, 14, 200)
    ax.plot(s, 1 / (1 + np.exp((s - mem["s_half"]) / mem["s_scale"])), color=C1, lw=1.4)
    ax.set_xlabel("Cumulative antigen stimulation")
    ax.set_ylabel("P(central memory)")
    ax.set_ylim(-0.02, 1.02)
    ax.text(0.97, 0.93, "location does not\nenter this rule", transform=ax.transAxes, ha="right",
            va="top", fontsize=6, color=INK)
    style(ax)
    panel(ax, "c", "Memory fate (imposed)")
    save(fig, "Fig1")


# =================================================================== Fig 2
def fig2(metrics, tc):
    fig, axs = plt.subplots(2, 3, figsize=(7.1, 4.6))
    fig.subplots_adjust(wspace=0.5, hspace=0.62)
    n = CFG["population"]["n_clones"]
    ctrl = metrics[metrics.scenario == "control"]

    # a: learning curves
    ax = axs[0, 0]
    lc = learning_curves("control")
    x = lc.index / 1e6
    for col in lc:
        ax.plot(x, lc[col], color=C1, lw=0.5, alpha=0.35)
    ax.plot(x, lc.mean(axis=1), color=C1, lw=1.5)
    for pol in ("textbook", "random"):
        r = ctrl[ctrl.policy == pol]["return"].mean() / n
        ax.axhline(r, color=POLICY_STYLE[pol][1], lw=1.0, ls="--")
        ax.text(x.max(), r, POLICY_STYLE[pol][0], ha="right", va="bottom", fontsize=6, color=INK)
    ax.text(x.max() * 0.3, lc.mean(axis=1).max() + 0.1, "Learned (10 seeds)", ha="left",
            va="bottom", fontsize=6, color=INK)
    ax.set_xlabel("Training steps (millions)")
    ax.set_ylabel("Return per clone")
    style(ax)
    panel(ax, "a", "Training")

    # b, c: time courses
    for ax, col, ylabel, log, letter, title, leg_loc in [
        (axs[0, 1], "antigen", "Antigen load (a.u.)", False, "b", "Pathogen", "upper right"),
        (axs[0, 2], "cells", "Antigen-specific T cells", True, "c", "T-cell response", "lower right"),
    ]:
        for pol, (label, color) in POLICY_STYLE.items():
            timecourse_band(ax, tc, pol, "control", col, color, log=log)
        if log:
            ax.set_yscale("log")
        # every panel names its policies, so each can be read on its own
        ax.legend(handles=[plt.Line2D([], [], color=c, lw=1.4, label=l) for l, c in POLICY_STYLE.values()],
                  loc=leg_loc, handlelength=1.4)
        ax.set_xlabel("Days after infection")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 18)
        style(ax)
        panel(ax, letter, title)

    # d-f: seed-level summaries
    rng = np.random.default_rng(1)

    def summary(ax, metric, scale, ylabel, letter, title):
        for i, (pol, (label, color)) in enumerate(POLICY_STYLE.items()):
            if pol == "ppo_control":
                dot_summary(ax, i, values_by_seed=seed_means(ctrl, metric, policy=pol) * scale,
                            color=color, rng=rng)
            else:
                dot_summary(ax, i, episode_values=ctrl[ctrl.policy == pol][metric] * scale, color=color)
        ax.set_xticks(range(3), ["Learned", "Textbook", "Random"])
        ax.set_xlim(-0.5, 2.7)
        ax.set_ylabel(ylabel)
        style(ax)
        panel(ax, letter, title)

    summary(axs[1, 0], "antigen_auc", 1, "Antigen burden (AUC, a.u. x day)", "d", "Cumulative burden")
    summary(axs[1, 1], "primed_frac", 100, "Precursor clones recruited (%)", "e", "Recruitment")

    # f: search strategy
    ax = axs[1, 2]
    situations = [("leave_ln_no_antigen", "LN without\nantigen"),
                  ("leave_ln_antigen", "LN presenting\nantigen")]
    for j, (pol, (label, color)) in enumerate(POLICY_STYLE.items()):
        for i, (metric, _) in enumerate(situations):
            x = i + (j - 1) * 0.26
            if pol == "ppo_control":
                m, lo, hi = ci95(seed_means(ctrl, metric, policy=pol))
            else:
                m, lo, hi = ci95(ctrl[ctrl.policy == pol][metric])
            ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="o", ms=4, color=color, mec="white",
                        mew=0.8, elinewidth=1.2, label=label if i == 0 else None)
    ax.set_xticks([0, 1], [s for _, s in situations])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(-0.03, 1.0)
    ax.set_ylabel("P(naive cell leaves LN) per 6 h\nduring infection")
    ax.legend(loc="upper right", handletextpad=0.2)
    style(ax)
    panel(ax, "f", "Learned search strategy")
    save(fig, "Fig2")


# =================================================================== Fig 3
FTY_STYLE = {"fty720_before": ("Before infection", C1), "fty720_day2": ("From day 2", C2)}


def fig3(tc, fty):
    fig = plt.figure(figsize=(7.1, 4.6))
    gs = fig.add_gridspec(2, 3, wspace=0.5, hspace=0.62)
    fty = fty.copy()
    fty["start"] = fty.start_day.map(lambda d: "before" if pd.isna(d) else f"day {d:g}")
    ctrl = fty[fty.scenario == "control"].groupby("seed").mean(numeric_only=True)
    drug = fty[fty.scenario == "fty720"].groupby(["efficacy", "start", "seed"]).mean(numeric_only=True)
    effs = sorted(fty.efficacy.unique())
    starts = ["before", "day 1", "day 2", "day 4"]
    line_starts = {"before": FTY_STYLE["fty720_before"], "day 2": FTY_STYLE["fty720_day2"]}

    # a: antigen time course at 95% egress block
    ax = fig.add_subplot(gs[0, 0])
    timecourse_band(ax, tc, "ppo_control", "control", "antigen", INK3, ls="--")
    for scen, (label, color) in FTY_STYLE.items():
        timecourse_band(ax, tc, "ppo_control", scen, "antigen", color)
    ax.legend(handles=[plt.Line2D([], [], color=INK3, ls="--", lw=1.4, label="No drug")] +
              [plt.Line2D([], [], color=c, lw=1.4, label=f"FTY720, {l.lower()}") for l, c in FTY_STYLE.values()],
              loc="upper right", handlelength=1.6, bbox_to_anchor=(1.02, 1.0))
    ax.set_xlim(0, 18)
    ax.set_xlabel("Days after infection")
    ax.set_ylabel("Antigen load (a.u.)")
    style(ax)
    panel(ax, "a", "FTY720, 95% egress block")

    # b: infections cleared, efficacy x start
    ax = fig.add_subplot(gs[0, 1])
    grid = np.array([[drug.loc[(e, s)].cleared.mean() * 100 for s in starts] for e in effs])
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(len(effs)):
        for j in range(len(starts)):
            v = grid[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v > 55 else INK)
    ax.set_xticks(range(len(starts)), ["before", "+1 d", "+2 d", "+4 d"])
    ax.set_yticks(range(len(effs)), [f"{e:.0%}" for e in effs])
    ax.set_xlabel("FTY720 start (relative to infection)")
    ax.set_ylabel("Egress block")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    panel(ax, "b", "Infections cleared (%)")

    # c: CM fraction
    ax = fig.add_subplot(gs[0, 2])
    m, lo, hi = ci95(ctrl.cm_frac)
    ax.axhspan(lo, hi, color=INK3, alpha=0.15, lw=0)
    ax.axhline(m, color=INK3, ls="--", lw=1.0)
    ax.text(0, m, "No drug", ha="left", va="bottom", fontsize=6, color=INK)
    for start, (label, color) in line_starts.items():
        stats_ = [ci95(drug.loc[(e, start)].cm_frac) for e in effs]
        mm = np.array([s[0] for s in stats_])
        ax.fill_between(range(len(effs)), [s[1] for s in stats_], [s[2] for s in stats_],
                        color=color, alpha=0.18, lw=0)
        ax.plot(range(len(effs)), mm, color=color, lw=1.4, marker="o", ms=3, label=label)
    ax.legend(loc="upper right", handlelength=1.4, title="FTY720 given", title_fontsize=6.5)
    ax.set_xticks(range(len(effs)), [f"{e:.0%}" for e in effs])
    ax.set_xlabel("Egress block")
    ax.set_ylabel("Central memory fraction")
    ax.set_ylim(0, None)
    style(ax)
    panel(ax, "c", "Memory composition")

    # d-f: redistribution out of blood, per phenotype
    for k, (pheno, title) in enumerate([("naive", "Naive"), ("cm", "Central memory"), ("em", "Effector memory")]):
        ax = fig.add_subplot(gs[1, k])
        ax.axhline(1, color=INK3, ls="--", lw=1.0)
        for start, (label, color) in line_starts.items():
            col = f"bloodfrac_{pheno}"
            stats_ = [ci95((drug.loc[(e, start)][col] / ctrl[col]).values) for e in effs]
            ax.fill_between(range(len(effs)), [s[1] for s in stats_], [s[2] for s in stats_],
                            color=color, alpha=0.18, lw=0)
            ax.plot(range(len(effs)), [s[0] for s in stats_], color=color, lw=1.4, marker="o", ms=3,
                    label=label)
        ax.set_xticks(range(len(effs)), [f"{e:.0%}" for e in effs])
        ax.set_ylim(0, 1.1)
        ax.set_xlabel("Egress block")
        if k == 0:
            ax.set_ylabel("Share in blood\n(FTY720 / no drug)")
        ax.text(0, 1.02, "No drug", ha="left", va="bottom", fontsize=6, color=INK)
        ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), handlelength=1.4,
                  title="FTY720 given", title_fontsize=6.5)
        style(ax)
        panel(ax, "def"[k], f"{title} cells in blood")
    save(fig, "Fig3")


# =================================================================== Fig S1
VARIANT_NAMES = {
    "baseline": "Baseline", "p_dLN_0.05": "Draining LN harder to find (5%)",
    "p_dLN_0.20": "Draining LN easier to find (20%)", "fold_1000": "Burst 1000-fold",
    "fold_16000": "Burst 16000-fold", "kill_credit_0": "Reward: burden only",
    "kill_credit_0.5": "Reward: kill credit 0.5", "kill_credit_2": "Reward: kill credit 2",
    "gamma_0.95": "Discount 0.95 (~5-day horizon)", "gamma_0.995": "Discount 0.995",
    "no_systemic_signal": "No systemic inflammation signal",
}


def figs1(sens):
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 3.0), sharey=True)
    fig.subplots_adjust(wspace=0.12)
    variants = list(VARIANT_NAMES)
    y = np.arange(len(variants))[::-1]
    rng = np.random.default_rng(2)
    for yi, v in zip(y, variants):
        d = sens[(sens.variant == v) & (sens.scenario == "control")]
        tb = d[d.policy == "textbook"].antigen_auc.mean()
        ppo = d[d.policy == "ppo_control"]
        rel = (seed_means(ppo, "antigen_auc") - tb) / tb * 100
        axs[0].scatter(rel, yi + rng.uniform(-0.12, 0.12, len(rel)), s=8, color=C1, alpha=0.55, lw=0)
        m, lo, hi = ci95(rel)
        axs[0].errorbar(m, yi - 0.3, xerr=[[m - lo], [hi - m]], fmt="o", ms=3.5, color=C1,
                        mec="white", mew=0.7, elinewidth=1.1)
        for metric, color, dy in [("leave_ln_no_antigen", C1, 0.12), ("leave_ln_antigen", C2, -0.12)]:
            m, lo, hi = ci95(seed_means(ppo, metric))
            axs[1].errorbar(m, yi + dy, xerr=[[m - lo], [hi - m]], fmt="o", ms=3.5, color=color,
                            mec="white", mew=0.7, elinewidth=1.1)
        f = sens[(sens.variant == v) & (sens.policy == "ppo_control")]
        for scen, color, dy in [("control", INK3, 0.12), ("fty720", C1, -0.12)]:
            m, lo, hi = ci95(seed_means(f[f.scenario == scen], "cm_frac"))
            axs[2].errorbar(m, yi + dy, xerr=[[m - lo], [hi - m]], fmt="o", ms=3.5, color=color,
                            mec="white", mew=0.7, elinewidth=1.1)
    axs[0].axvline(0, color=INK3, lw=0.8)
    axs[0].set_yticks(y, [VARIANT_NAMES[v] for v in variants])
    axs[0].set_xlabel("Antigen burden, learned vs textbook (%)")
    axs[0].legend(handles=[plt.Line2D([], [], color=C1, marker="o", ls="", ms=4, label="Learned (PPO), per seed"),
                           plt.Line2D([], [], color=INK3, lw=0.8, label="Textbook rules (reference)")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.17), handletextpad=0.2)
    axs[1].set_xlabel("P(naive cell leaves LN) per 6 h")
    axs[1].set_xlim(-0.03, 1)
    axs[2].set_xlabel("Central memory fraction")
    axs[1].legend(handles=[plt.Line2D([], [], color=C1, marker="o", ls="", ms=4, label="LN without antigen"),
                           plt.Line2D([], [], color=C2, marker="o", ls="", ms=4, label="LN presenting antigen")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.17), handletextpad=0.2)
    axs[2].legend(handles=[plt.Line2D([], [], color=INK3, marker="o", ls="", ms=4, label="No drug"),
                           plt.Line2D([], [], color=C1, marker="o", ls="", ms=4, label="FTY720 (95%, before)")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.17), handletextpad=0.2)
    for ax, letter, title in zip(axs, "abc", ["Advantage of learning", "Search strategy", "FTY720 and memory"]):
        ax.xaxis.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        panel(ax, letter, title)
        ax.texts[-1].set_x(-0.05 if ax is not axs[0] else -1.25)
    save(fig, "FigS1")


# =================================================================== Fig S2
def figs2(tc):
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.3))
    fig.subplots_adjust(wspace=0.5)
    styles = {"ppo_control": ("With expansion", C1), "ppo_no_expansion": ("Without expansion", C2)}
    for ax, col, ylabel, log, letter, title in [
        (axs[0], "antigen", "Antigen load (a.u.)", False, "a", "Pathogen"),
        (axs[1], "cells", "Antigen-specific T cells", True, "b", "T-cell response"),
    ]:
        for pol, (label, color) in styles.items():
            timecourse_band(ax, tc, pol, "control", col, color, label=label, log=log)
        if log:
            ax.set_yscale("log")
        ax.set_xlim(0, 18)
        ax.set_xlabel("Days after infection")
        ax.set_ylabel(ylabel)
        style(ax)
        panel(ax, letter, title)
    axs[0].legend(loc="upper left", handlelength=1.4)
    axs[1].legend(loc="upper left", handlelength=1.4)
    ax = axs[2]
    for cond, (label, color) in [("control", styles["ppo_control"]), ("no_expansion", styles["ppo_no_expansion"])]:
        lc = learning_curves(cond)
        ax.plot(lc.index / 1e6, lc.mean(axis=1), color=color, lw=1.4, label=label)
        lo, hi = lc.min(axis=1), lc.max(axis=1)
        ax.fill_between(lc.index / 1e6, lo, hi, color=color, alpha=0.18, lw=0)
    ax.legend(loc="center right", handlelength=1.4)
    ax.set_xlabel("Training steps (millions)")
    ax.set_ylabel("Return per clone")
    style(ax)
    panel(ax, "c", "Training (range of 10 seeds)")
    save(fig, "FigS2")


if __name__ == "__main__":
    metrics, tc, fty, sens = load()
    fig1()
    fig2(metrics, tc)
    fig3(tc, fty)
    figs1(sens)
    figs2(tc)
