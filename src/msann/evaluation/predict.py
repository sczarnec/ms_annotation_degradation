from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


from msann.config import params


def scan_slices(cache_dir, key):
    """Return slices sorted ascending"""

    # read the cache index info data and sort
    index = pd.read_csv(Path(cache_dir) / "slice_index.csv")
    z = index.loc[index["key"]==key, "z"].to_numpy()
    if len(z) == 0:
        raise ValueError("you forgot to build experiment cache before running this")

    return np.sort(z)


# no gradient tracking for inference
@torch.no_grad()
def predict_probs(model, cache_dir, key, z_list, device, batch_size=None):
    """Return predicted probs at inference"""

    # pass batch size or use param setting
    batch_size = batch_size or params["evaluation"]["predict_batch_size"]
    # paddings for model
    pad_h = (params["dataset"]["pad_dim"][0])
    pad_w = (params["dataset"]["pad_dim"][1])

    # load image volumes
    # memory map so we dont load whole volume at once
    img = np.load(Path(cache_dir) / f"{key}_img.npy", mmap_mode="r")
    n_z, l, h, w = img.shape

    # initialize predicted prob array
    prob = np.zeros((n_z, h, w), dtype=np.float32)
    # inference mode for model
    model.eval()

    # loop through batches of axial slices (z list). batches makes it easier on memory for inference
    for i in range(0, len(z_list), batch_size):

        z_set = [int(z) for z in z_list[i:i + batch_size]]
        batch = [np.asarray(img[z], dtype=np.float32) for z in z_set]

        # stack batch slices and move to gpu
        x = torch.from_numpy(np.stack(batch)).to(device)
        # pad images
        x = F.pad(x, (0, pad_w - w, 0, pad_h - h))

        # output logits, convert to 0-1 w sigmoid activation, remove padding, move back to cpu
        probs = torch.sigmoid(model(x))[:, 0, :h, :w]
        prob[z_set] = probs.float().cpu().numpy()

    return prob


# NOTE: we probably dont need to save out. As long as we are confident in our threshold, which will be tested after pretraining on validation set

def compress_probs(prob):
    """
    Compress probs if we want to store them
    This is lossy but it is just for storage. Metrics are computed before this point    
    """

    return np.rint(np.clip(prob, 0.0, 1.0) * 255).astype(np.uint8)


def extract_probs(comp):
    """Reverse compression of stored probs"""

    return comp.astype(np.float32) / 255.0