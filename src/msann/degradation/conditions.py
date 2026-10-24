from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import ndimage

from msann.degradation.erosion import erode_lesion

dim_structure = ndimage.generate_binary_structure(3,1)
degradation_types = ("regular", "small_remove", "large_remove", "large_erode")


## Helper funcs for the lesion changes




def label_lesions(mask):
    """Turn lesions into ids. Record sizes"""
    # this guy labels a lesion as a lesion when it meets connectivity requirement (6 connectivity rn)
    labeled, n = ndimage.label(np.asarray(mask)>0, structure=dim_structure)
    # record sizes of these too
    sizes = np.bincount(labeled.ravel(), minlength = n+1)[1:]

    return labeled, sizes

def n_to_remove(n_lesions, level):
    """Return a guarded number of lesions to remove for a given level of small removal"""

    if n_lesions == 0:
        return 0

    # what percentage to remove based on level
    # set to ceiling, so we round up (added float guard for celing rounding)
    k = int(np.ceil(level * n_lesions - 1e-9))

    # guard k against returning nothing
    guarded_k = min(max(k,1), n_lesions)
    if k == 0:
        print(f"Warning: this sample only has 1 small lesion removed for level {level} bc level returned k=0 initially")

    return guarded_k


def smallest_first_ids(sizes):
    """Sort lesions smallest to largest"""

    ids = np.arange(1, len(sizes) + 1)

    return ids[np.lexsort((ids, sizes))]


def largest_id(sizes):
    """Return largest id"""

    ids = np.arange(1, len(sizes) + 1)

    return int(ids[np.lexsort((ids, -sizes))[0]])


def remove_lesions(labeled, ids):
    """Remove lesions"""

    # create an array mask for when there needs to be a removal based on the ids
    kept = np.zeros(int(labeled.max() + 1), dtype = bool)
    kept[1:] = True
    kept[list(ids)] = False

    return kept[labeled]


## Now classes and main functions


@dataclass(frozen=True)
class Condition:

    """Validates the degradation type and level"""

    deg_type: str
    level: float | None=None

    def __post_init__(self):
        # Real deg type?
        if self.deg_type not in degradation_types:
            raise ValueError("deg type not present")
        needs_level = self.deg_type in ("small_remove", "large_erode")
        # If its degraded, we need a level od degradation between 0-1
        # Large erode is static so we dont need to define a level
        if needs_level != (self.level is not None):
            raise ValueError("you need a degradation level for this deg type")
        if self.level is not None and not 0 < self.level < 1:
            raise ValueError("deg level must be between 0-1")

    @property
    def cond_id(self):
        if self.level is None:
            return self.deg_type
        else:
            return f"{self.deg_type}_p{round(self.level*100):02d}"



@dataclass
class CorruptionResult:
    """Contains info from apply_condition. Mask, deleted mask footprint, and info/record"""
    mask: np.ndarray
    footprint: np.ndarray
    record: dict



def apply_condition(mask, condition: Condition):

    # Lesion if mask > 0
    base = np.asarray(mask) > 0
    # label the lesions
    labeled, sizes = label_lesions(base)

    # how many lesions do we have
    n = len(sizes)
    # total mask lesion voxel sum
    before = int(base.sum())

    # info about lesions: initialize
    lesion_info = {"cond_id": condition.cond_id,
           "deg_type": condition.deg_type,
           "level":condition.level,
           "n_lesions":n,
           "voxels_orig": before
           }

    # unchanged lession ignore
    if condition.deg_type == "regular":
        out = base.copy()

    # smallest removal
    elif condition.deg_type == "small_remove":
        # how many to remove, sort smallest to largest, 
        k = n_to_remove(n, condition.level)
        ids = [int(i) for i in smallest_first_ids(sizes)[:k]]
        # remove lesions
        out = remove_lesions(labeled, ids)

        # adds removal info
        lesion_info.update(k_removed=k, frac_count_removed=k / n if n else 0.0, sizes_removed=[int(sizes[i-1]) for i in ids])

    # largest removal
    elif condition.deg_type == "large_remove":
        # finds largest lesion and removes
        argmax_id = largest_id(sizes)
        out = remove_lesions(labeled, [argmax_id])
        # adds removal info
        lesion_info.update(k_removed=1, sizes_removed=[int(sizes[argmax_id-1])])

    # large erode
    elif condition.deg_type == "large_erode":

        # find largest id
        argmax_id = largest_id(sizes)
        # boolean array to identify the largest lesion
        lesion = labeled == argmax_id
        eroded, info = erode_lesion(lesion, 1.0 - condition.level)

        out = (base & ~lesion) | eroded
        lesion_info.update(
            lesion_voxels_orig = info["size_orig"],
            lesion_voxels_after = info["size_after"],
            lesion_removed_nominal=condition.level,
            lesion_removed_realized=1.0 - info["size_after"] / info["size_orig"],
            overshoot_voxels=info["overshoot"],
        )

    # else means its not a valid deg type, raise error
    else:
        raise ValueError(f"{condition.deg_type} isnt a valid deg type")

    # sum of voxels after
    after = int(out.sum())

    # records more lesion info about the volumes
    lesion_info.update(voxels_after=after, voxels_removed = before - after, frac_volume_removed=(before -  after) / before if before else 0.0)

    # returns degraded mask (changed back to int from bool), what was degraded from the mas as footprint, and record)
    return CorruptionResult(mask=out.astype(np.uint8), footprint=base&~out, record=lesion_info)



def conditions_from_params(p):
    """Turns params into condition class objects"""

    conds = []
    if p["include_regular"]:
        conds.append(Condition("regular"))
    conds += [Condition("small_remove", float(v)) for v in p["small_lesion_removals"]]
    if p["large_remove"]:
        conds.append(Condition("large_remove"))
    conds+= [Condition("large_erode", float(v)) for v in p["large_lesion_erosions"]]

    return conds



def build_condition_table(patient_ids, conditions):
    """Builds condition table. Meant to track experiments for future run. Patient, experiment level"""

    rows = []
    for priority, c in enumerate(conditions):
        for pid in patient_ids:
            rows.append({"run_id": f"{pid}__{c.cond_id}", "patient_id": pid, "cond_id": c.cond_id, "deg_type": c.deg_type,
                        "level": c.level, "priority": priority})

    table = pd.DataFrame(rows)

    return table