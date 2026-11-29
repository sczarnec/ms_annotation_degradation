import numpy as np
from scipy import ndimage
import heapq




def erode_lesion(lesion, retain_fraction):
    """Function to erode lesions"""

    # count lesion voxels
    size = int(lesion.sum())
    # kept voxels (added float guard for ceil func)
    target_voxels = int(np.ceil(retain_fraction* size - 1e-9))
    info = {"size_orig": size, "target_voxels": target_voxels}

    # guard against size 0 or targ voxels exceeding orig size
    if size == 0 or target_voxels >= size:
        print(f"Warning: this lesion's target is > size or size is 0")
        info.update(size_after = size, overshoot = 0)
        return lesion.copy(), info

    # find indices of lesion and create tuple with them
    idx = np.argwhere(lesion)
    low, high = idx.min(axis=0), idx.max(axis=0) +1
    box = tuple(slice(int(a), int(b)) for a, b in zip(low, high))
    # add padding (neighbors out of the bounds otherwise)
    crop = np.pad(lesion[box],1)

    # euclidean distance for each voxel to nearest background
    depth = ndimage.distance_transform_edt(crop)

    # keep coordinates of voxwls in the box
    coords = np.argwhere(crop)

    # record distance of all voxels to the centroid
    centroid = coords.mean(axis=0)
    dist = np.zeros(crop.shape)
    dist[tuple(coords.T)] = np.linalg.norm(coords - centroid, axis=1)
    # unique indices for voxels, deterministic
    flat = np.arange(crop.size).reshape(crop.shape)


    # find deepest voxel (w centroid and lowest indx tiebreaks)
    # cant just sort all for our problem here (wouldnt guarantee connectivity). Use heap algo below
    d = depth[tuple(coords.T)]
    seed = tuple(
        coords[np.lexsort((flat[tuple(coords.T)],
                           dist[tuple(coords.T)], -d))[0]]
        )

    # initialize arrays for which voxels are kept, which ones alread chosen, 
    kept = np.zeros(crop.shape, dtype=bool)
    queued = np.zeros(crop.shape, dtype=bool)
    queued[seed] = True
    # hold the tuples of the candidate blob. these haven't been added yet but are evalated in the algo to be kept
    # start w just the seed
    blob = [(-depth[seed], dist[seed], flat[seed], seed)]

    # 6 connect neighboring voxels
    neighbors = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))

    # iterate while we are under target
    n_kept = 0
    while blob and n_kept < target_voxels:
        # take best candidate and returns its vol tuple
        best_cand = heapq.heappop(blob)[-1]
        # record kept stats
        kept[best_cand] = True
        n_kept += 1
        # loopp through neighboring voxels to add to the candidate blob
        for c_x, c_y, c_z in neighbors:
            neighbor_coords = (best_cand[0] + c_x, best_cand[1] + c_y, best_cand[2] + c_z)
            # if it is one of the lesion voxels (not just passing) and it has not been added already
            if crop[neighbor_coords] and not queued[neighbor_coords]:
                queued[neighbor_coords] = True
                # add neighbor to candidates
                heapq.heappush(blob, (-depth[neighbor_coords], dist[neighbor_coords], flat[neighbor_coords], neighbor_coords))

    if n_kept < target_voxels:
        raise ValueError("There were voxels the algo couldn't reach. Investigate")

    # store eroded lesion, move one voxel padding
    eroded = np.zeros_like(lesion)
    eroded[box] = kept[1:-1, 1:-1, 1:-1]
    # update info. overshoot should always be 0 now
    info.update(size_after=n_kept, overshoot=n_kept - target_voxels)

    return eroded, info



