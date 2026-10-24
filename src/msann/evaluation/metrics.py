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


# TODO: gotta do more research on what metrics we will prioritize and evaluate.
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
        # this guy is not standard but used in the original SSTL paper
        # TODO: should we keep this avd metric? look into their purpose for using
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
    """Helper for determining if a predicted and true lesion overlaps at all"""
    # TODO: look into how good this metric is to evaluate again. Not sure it should be one of our primary metrics.
    hit = np.zeros(n + 1, dtype=bool)
    # hit rate for target if comp  overlaps
    hit[np.unique(target[comp])] = True
    hit[0] = False
    return hit



def lesion_metrics(lab_true, sizes_true, lab_pred, sizes_pred, pred, truth, min_voxels):
    """Compute lesion level metrics"""

    # TODO: just counting something as a hit if one voxel overlap for now. should we change?
    ## arrays of results
    # count lesions as true and pred lesions if > min voxels
    big_t = sizes_true >= min_voxels
    big_p = sizes_pred >= min_voxels
    # for true lesion, does pred overlap?
    hit_t = _touched(lab_true, len(sizes_true), pred)[1:]
    # for pred lesion, dfoes true overlap?
    hit_p = _touched(lab_pred, len(sizes_pred), truth)[1:]

    ## counts of those arrays
    n_true = int(big_t.sum())
    n_pred = int(big_p.sum())
    n_true_hit = int((hit_t & big_t).sum())
    n_pred_false = int((~hit_p & big_p).sum())

    results = {
        "les_n_true": n_true,
        "les_true_hit": n_true_hit,
        "les_sens": _ratio(n_true_hit, n_true),
        "les_n_pred": n_pred,
        "les_pred_false": n_pred_false,
        "les_fdr": _ratio(n_pred_false, n_pred)
    }

    return results


def new_lesion_counts(lab_true, sizes_true, baseline_truth, pred, min_voxels):
    """Metrics for new lesions. Meant for followup scans. Finds the new lesions appearing as well as if we found them"""

    n = len(sizes_true)
    touches_baseline = _touched(lab_true, n, baseline_truth)[1:]
    # new true lesions in followup scan
    is_new = ~touches_baseline & (sizes_true >= min_voxels)
    # did we detect those?
    detected = _touched(lab_true, n, pred)[1:]

    dict = {"new_n": int(is_new.sum()), "new_hit": int((is_new & detected).sum())}

    return dict


def footprint_region_sens(pred, truth, footprint, pad):
    """For removed footprint, how much of actual true lesion does model detect after fine tuning"""

    # for regular condition, return nothing
    if not footprint.any():
        return {"ftpr_region_voxels": 0, "ftpr_region_truth_voxels": 0, "ftpr_region_tp": 0, "ftpr_region_sens": float("nan")}

    # pad footprint region
    # research suggested this to not penalize accuracy in footprint region for very small differences in followup scans
    # TODO: 2 padding is baseline here. investigate further what correct padding is
    footprint_region = ndimage.binary_dilation(
        footprint,
        structure = dim_structure,
        iterations = pad) if pad > 0 else footprint

    # true voxels within footprint region
    t = truth & footprint_region

    # how many true
    n_t = int(t.sum())

    # true positives
    tp = int((pred & t).sum())

    return {"ftpr_region_voxels": int(footprint_region.sum()), "ftpr_region_truth_voxels": n_t, "ftpr_region_tp": tp, "ftpr_region_sens": _ratio(tp, n_t)}



def evaluate_scan(pred,
                  truth,
                  baseline_truth = None,
                  footprint=None,
                  min_voxels = None,
                  footprint_region_pad = None):

    """Main function to compute all of these metrics. Includes voxel volume metrics, lesion level metrics, and footprint region"""

    eval = params["evaluation"]

    # min voxels from definition or scan
    min_voxels = eval["min_lesion_voxels"] if min_voxels is None else min_voxels
    # footprint region padding
    footprint_region_pad = eval["footprint_region_pad"] if footprint_region_pad is None else footprint_region_pad
    # pred and true voxels
    pred = np.asarray(pred)
    truth = np.asarray(truth)

    # compute voxel volume metrics
    out = volume_metrics(pred, truth)
    # lesion arrays and sizes
    lab_t, sz_t = label_lesions(truth)
    lab_p, sz_p = label_lesions(pred)
    out.update(lesion_metrics(lab_t, sz_t, lab_p, sz_p, pred, truth, min_voxels))

    # new lesion metrics
    if baseline_truth is not None:
        out.update(new_lesion_counts(lab_t, sz_t, np.asarray(baseline_truth), pred, min_voxels))

    # footprint region metrics
    if footprint is not None:
        out.update(footprint_region_sens(pred, truth, np.asarray(footprint), footprint_region_pad))

    # return all outputs
    return out


