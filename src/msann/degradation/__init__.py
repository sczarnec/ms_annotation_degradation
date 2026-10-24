from msann.degradation.conditions import (
    Condition,
    CorruptionResult,
    apply_condition,
    build_condition_table,
    conditions_from_params,
)
from msann.degradation.erosion import erode_lesion
from msann.degradation.lesions import(
    label_lesions,
    largest_id,
    n_to_remove,
    remove_lesions,
    smallest_first_ids,
)