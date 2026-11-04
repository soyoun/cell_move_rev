"""Seed-level statistics from results/metrics.csv.

    python summarize.py --metrics results/metrics.csv --out results/summary.csv

Statistical unit = independent training seed. Evaluation episodes are averaged
within each seed first. Reported for every metric: mean, 95% CI (t), and
  * PPO vs baseline: one-sample t-test of seed means against the baseline mean
    (baselines involve no training), effect size d = (mean - baseline) / SD;
  * control vs FTY720: paired t-test across seeds (same policy, same episodes),
    effect size d_z = mean difference / SD of differences;
  * Shapiro-Wilk test of the seed means (or paired differences) for normality,
    with a Wilcoxon signed-rank p-value as the non-parametric check.
"""

import argparse

import numpy as np
import pandas as pd
from scipy import stats

METRICS = [
    "naive_ln_dwell_h", "blood_dwell_h", "primed_frac", "time_to_tissue_h", "burst_size",
    "peak_day", "eff_tissue_frac", "eff_ln_frac", "eff_blood_frac", "cleared", "clearance_day",
    "antigen_auc", "memory_cells", "cm_frac", "leave_ln_no_antigen", "leave_ln_antigen",
    "blood_naive", "blood_effector", "blood_cm", "blood_em",
    "bloodfrac_naive", "bloodfrac_effector", "bloodfrac_cm", "bloodfrac_em",
]


def ci95(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def test_block(x, mu=None, y=None):
    """One-sample (x vs mu) or paired (x vs y) test with normality check and effect size."""
    x = np.asarray(x, dtype=float)
    d = x - mu if y is None else x - np.asarray(y, dtype=float)
    d = d[~np.isnan(d)]
    if len(d) < 3 or np.allclose(d, d[0]):
        return {}
    t = stats.ttest_1samp(d, 0.0)
    return {
        "diff": d.mean(),
        "effect_size": d.mean() / d.std(ddof=1),
        "t": t.statistic,
        "p_t": t.pvalue,
        "p_shapiro": stats.shapiro(d).pvalue,
        "p_wilcoxon": stats.wilcoxon(d).pvalue,
        "n_seeds": len(d),
    }


def summarize(df, ppo="ppo_control"):
    metrics = [m for m in METRICS if m in df.columns]
    seed_means = df[df.policy == ppo].groupby(["scenario", "seed"])[metrics].mean()
    base = df[df.policy != ppo].groupby(["policy", "scenario"])[metrics].mean()
    rows = []
    for m in metrics:
        for scen in ["control", "fty720"]:
            x = seed_means.loc[scen, m]
            lo, hi = ci95(x)
            rows.append({"metric": m, "scenario": scen, "policy": ppo, "mean": x.mean(),
                         "ci_low": lo, "ci_high": hi})
            for b in ["textbook", "random"]:
                mu = base.loc[(b, scen), m]
                rows.append({"metric": m, "scenario": scen, "policy": b, "mean": mu,
                             "comparison": f"{ppo} vs {b}", **test_block(x, mu=mu)})
        rows.append({"metric": m, "scenario": "fty720 - control", "policy": ppo,
                     "comparison": "paired by seed",
                     **test_block(seed_means.loc["fty720", m].values, y=seed_means.loc["control", m].values)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="results/metrics.csv")
    ap.add_argument("--out", default="results/summary.csv")
    ap.add_argument("--ppo", default="ppo_control")
    a = ap.parse_args()
    out = summarize(pd.read_csv(a.metrics), a.ppo)
    out.to_csv(a.out, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print(out.round(3).to_string(index=False))
