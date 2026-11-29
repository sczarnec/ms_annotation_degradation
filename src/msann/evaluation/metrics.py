import numpy as np
from scipy import ndimage

from msann.config import params
from msann.degradation.conditions import label_lesions


# 6 connectivity baseline
dim_structure= ndimage.generate_binary_structure(3, 1)


def _ratio(num, den):
    """Helper for safeguarding ratio computations"""
    if den > 0:
        return num / den
    else:
        return float("nan")


# NOTE: likely going to prioritize region metrics, hit rates, dice, and sens
def volume_metrics(pred, truth):
    """Takes in prediction and true mask. Calculates overall voxel metrics based on these"""

    # metrics prettyl self explanatory
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())

    v_pred = tp+fp
    v_true =  tp+fn

    results = {
        # added empty guard for dice here
        "dice": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0,
        "sensitivity": _ratio(tp, v_true),
        "precision": _ratio(tp, v_pred),
        # absolute vol difference metrics
        "avd": _ratio(abs(v_pred - v_true), v_true),
        # this guy is not standard but used in the original SSTL paper. probably will use normal avd but leave in for analysis
        "avd_pred": _ratio(abs(v_true - v_pred),v_pred),
        # over v under predicted
        "vol_diff_signed": _ratio(v_pred - v_true, v_true),
        "vol_true": v_true,
        "vol_pred": v_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }

    return results


def _touched(target, n, comp):
    """Helper for determining if a predicted and true lesion overlaps at all (one voxel overlap)"""
    hit = np.zeros(n + 1, dtype=bool)
    # hit rate for target if comp  overlaps
    hit[np.unique(target[comp])] = True
    hit[0] = False
    return hit



def lesion_metrics(lab_true, sizes_true, lab_pred, sizes_pred, pred, truth, min_voxels, hit_fraction):
    """
    Compute lesion level metrics

    For hit rates, we have a relaxed and a strict metric. Relaxed just needs one voxel overlap. Strict needs 10%
    """

    ## arrays of results
    # count lesions as true and pred lesions if > min voxels
    big_t = sizes_true >= min_voxels
    big_p = sizes_pred >= min_voxels

    # for true lesion, does pred overlap? (relaxed criterium)
    hit_t = _touched(lab_true, len(sizes_true), pred)[1:]
    # for pred lesion, dfoes true overlap?
    hit_p = _touched(lab_pred, len(sizes_pred), truth)[1:]

    # strict hit criterium: pred covers at least 10% of the true volume
    covered = np.bincount(lab_true[pred], minlength=len(sizes_true) + 1)[1:]
    hit_t_frac = (covered / sizes_true) >= hit_fraction

    ## counts of those arrays
    n_true = int(big_t.sum())
    n_pred = int(big_p.sum())
    n_true_hit = int((hit_t & big_t).sum())
    n_true_hit_frac = int((hit_t_frac & big_t).sum())
    n_pred_false = int((~hit_p & big_p).sum())

    frac_suffix = int(round(hit_fraction*100))

    results = {
        "les_n_true": n_true,
        "les_true_hit": n_true_hit,
        "les_sens": _ratio(n_true_hit, n_true),
        f"les_true_hit_{frac_suffix}": n_true_hit_frac,
        f"les_sens_{frac_suffix}": _ratio(n_true_hit_frac, n_true),
        "les_n_pred": n_pred,
        "les_pred_false": n_pred_false,
        "les_fdr": _ratio(n_pred_false, n_pred)
    }

    return results


def new_lesion_counts(lab_true, sizes_true, baseline_truth, pred, min_voxels, hit_fraction):
    """Metrics for new lesions. Meant for followup scans"""

    n = len(sizes_true)
    touches_baseline = _touched(lab_true, n, baseline_truth)[1:]
    # new true lesions in followup scan
    is_new = ~touches_baseline & (sizes_true >= min_voxels)
    # did we detect those? (any overlap)
    detected = _touched(lab_true, n, pred)[1:]

    # voxels of each true lesion covered by the prediction
    covered = np.bincount(lab_true[pred], minlength=n+1)[1:]
    # detected lesion (strict )
    detected_frac = (covered / np.maximum(sizes_true, 1)) >= hit_fraction

    # how much of the new lesion volume did we predict/segment
    new_vox = int(sizes_true[is_new].sum())
    new_vox_tp = int(covered[is_new].sum())

    frac_suffix = int(round(hit_fraction*100))

    dict = {
        "new_n": int(is_new.sum()),
        "new_hit": int((is_new & detected).sum()),
        f"new_hit_{frac_suffix}": int((is_new & detected_frac).sum()),
        "new_vox": new_vox,
        "new_vox_tp": new_vox_tp,
        "new_vox_sens": _ratio(new_vox_tp, new_vox),
    }

    return dict



def _region_stats(pred, truth, region):
    """Stats for a footprint region"""
    t = truth & region
    n_t = int(t.sum())
    tp = int((pred&t).sum())
    stats = {
        "voxels": int(region.sum()),
        "truth_voxels": n_t,
        "tp": tp,
        "sens": _ratio(tp, n_t),
    }

    return stats
    

def footprint_region_sens(pred, truth, footprint, pads):
    """For removed footprint, how much of actual true lesion does model detect after fine tuning"""

    footprint = footprint.astype(bool)
    pads = sorted(set(pads))

    # for regular condition, return nothing
    if not footprint.any():
        stats = {p: {"voxels": 0, "truth_voxels": 0, "tp": 0, "sens": float("nan")} for p in pads}
    else:
        stats = {}
        region = footprint
        done = 0
        for p in pads:
            if p > done:
                region = ndimage.binary_dilation(region, structure=dim_structure, iterations=p - done)
                done = p
            stats[p] = _region_stats(pred, truth, region)

    out = {}
    for p in pads:
        out.update({f"ftpr_region_{k}_pad{p}": v for k, v in stats[p].items()})

    return out   


def evaluate_scan(pred,
                  truth,
                  baseline_truth = None,
                  footprint=None,
                  min_voxels = None,
                  hit_fraction=None,
                  footprint_region_pads=None,):

    """Main function to compute all of these metrics. Includes voxel volume metrics, lesion level metrics, and footprint region"""

    eval = params["evaluation"]

    # min voxels from definition or scan
    min_voxels = eval["min_lesion_voxels"] if min_voxels is None else min_voxels
    # footprint region padding
    footprint_region_pads = eval["footprint_region_pads"] if footprint_region_pads is None else footprint_region_pads
    # fraction criteria for overlap being a 'hit'
    hit_fraction = eval["lesion_hit_fraction"] if hit_fraction is None else hit_fraction
    # pred and true voxels
    pred = np.asarray(pred)
    truth = np.asarray(truth)

    # compute voxel volume metrics
    out = volume_metrics(pred, truth)
    # lesion arrays and sizes
    lab_t, sz_t = label_lesions(truth)
    lab_p, sz_p = label_lesions(pred)
    out.update(lesion_metrics(lab_t, sz_t, lab_p, sz_p, pred, truth, min_voxels, hit_fraction))

    # new lesion metrics
    if baseline_truth is not None:
        out.update(new_lesion_counts(lab_t, sz_t, np.asarray(baseline_truth), pred, min_voxels, hit_fraction))

    # footprint region metrics
    if footprint is not None:
        out.update(footprint_region_sens(pred, truth, np.asarray(footprint), footprint_region_pads))


    # return all outputs
    return out


