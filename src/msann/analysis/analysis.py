import numpy as np
import pandas as pd
from scipy import stats

from msann.config import analysis_params

conditions = analysis_params["conditions"]

def holm(p):
    """
    We are computing p-values for multiple metrics. Odds are we end up with a false positive

    This adjusts by multiplying each p-value (in ascending order) by the range of (1, total p-values)

    A little less conservative than Bonferroni since the factors go from total p-value count to 1
    """

    # ensure non NaN p vals
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    pv = p[ok]
    order = np.argsort(pv)
    m = len(pv)
    adj = np.empty(m)

    # initiaize output array and max counter
    out = np.full(len(p), np.nan)
    run = 0

    # iterate through adjustments
    for rank, i in enumerate(order):
        # adjusted p value can never be lower than a lower raw score
        run = max(run, (m - rank) * pv[i])
        adj[i] = min(run, 1)

    out[ok] = adj

    return out


def boot_ci(x, n=10000, seed=0, alpha=0.05):
    """Bootstrap effects for CI"""

    rng = np.random.default_rng(seed)

    # drop NaN
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]

    # sample and find means
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(1)

    # return means and 2.5/97.5 percentiles for CI
    output = np.quantile(means, [alpha / 2, 1 - alpha / 2])

    return output


def wilcox_p(x):
    """
    Function to perform wilcox signed rank test

    Ex: Tests whether difference between condition and regular results are significant based on 24 patients' differences (returns p value)
    """

    # drop NaNs
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]

    if len(x) < 2 or np.all(x == 0):
        return np.nan

    # compute pvalue
    pval = stats.wilcoxon(x).pvalue
    
    return pval


def patient_level(d):
    """
    Aggregate patient-level metrics

    Note on pooling vs averaged metrics:
    We Pooled the footprint and new det metrics since denominators are small
    We don't want to average those and have high variance (e.g. some being 0s and 1s)
    Even though the other sens and prec are averaged, we want to keep these three pooled
    """

    # aggregate metrics
    g = d.groupby(["cond_id", "epoch", "patient_id"])
    out = g.agg(dice=("dice", "mean"),
                les_sens_10=("les_sens_10", "mean"),
                sens=("sensitivity", "mean"),
                prec=("precision", "mean"),
                new_n=("new_n", "sum"),
                new_hit=("new_hit", "sum"),
                new_hit_10=("new_hit_10", "sum"),
                ftpr_tp=("ftpr_region_tp_pad0", "sum"),
                ftpr_truth=("ftpr_region_truth_voxels_pad0", "sum")).reset_index()
    # NaN zero replaced for division
    nn = out.new_n.where(out.new_n > 0)
    # compute other ratio metrics from raws
    out["new_det"] = out.new_hit / nn
    out["new_det_10"] = out.new_hit_10 / nn
    out["ftpr_sens"] = out.ftpr_tp / out.ftpr_truth.where(out.ftpr_truth > 0)

    return out

def ref_level(r):
    """
    Have to compute reference footprint metrics separately since we forgot about them in initial run and used a separate script

    Same metrics but structured slightly differently
    """

    # recompute raw metrics
    g = r.groupby(["ref_cond_id", "epoch", "patient_id"]).agg(
        tp=("ftpr_region_tp_pad0", "sum"),
        truth=("ftpr_region_truth_voxels_pad0", "sum")).reset_index()
    # recompute sensitivity
    g["ref_sens"] = g.tp / g.truth.where(g.truth > 0)

    output = g.rename(columns={"ref_cond_id": "cond_id"})[["cond_id", "epoch", "patient_id", "ref_sens"]]

    return output


def effects(pl, epoch, mets, ref=None, conds=conditions):
    """Calculate patient effects"""

    # what epoch we looking at
    p = pl[pl.epoch == epoch]
    # baseline referemce
    base = p[p.cond_id == "regular"].set_index("patient_id")

    # iterate over conditions
    rows = []
    for c in conds:
        cur = p[p.cond_id == c].set_index("patient_id").reindex(base.index)
        # iterate over metrics
        for m in mets:
            # modified ref footprint since its different
            if m == "ftpr_recovery":
                if ref is None:
                    continue
                r = ref[(ref.cond_id == c) & (ref.epoch == epoch)].set_index("patient_id").reindex(base.index)
                eff = cur["ftpr_sens"] - r["ref_sens"]
            # else, calculate effect as usual
            else:
                eff = cur[m] - base[m]

            rows.append(pd.DataFrame({"patient_id": base.index, "cond_id": c, "metric": m, "effect": eff.values}))

    output = pd.concat(rows, ignore_index=True)

    return output


def summarize(long, do_holm=False):

    # iterate over condition, metrics
    rows = []
    for (c, m), g in long.groupby(["cond_id", "metric"], sort=False):
        # drop nans
        x = g.effect.dropna().values
        if len(x) < 2:
            continue
        # get bootstrapped CI
        lo, hi = boot_ci(x)
        # compute metrics and pvalues
        rows.append(dict(cond_id=c, metric=m, n=len(x), mean=x.mean(), lo=lo, hi=hi, p=wilcox_p(x), n_worse=int((x < 0).sum())))
        
    s = pd.DataFrame(rows)

    # use holm adjustment if requested
    if do_holm:
        s["p_holm"] = holm(s.p.values)
        
    return s