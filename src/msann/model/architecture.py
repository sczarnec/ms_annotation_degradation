import torch
from monai.networks.nets import BasicUNet

from msann.config import params


# TODO: confirm 5 layers and all these placeholders are best for model
def build_unet():

    m = params["model"]

    return BasicUNet(
        spatial_dims=2,
        # In with FLAIR, T1, T2; out with one channel
        in_channels=m["in_channels"],
        out_channels=m["out_channels"],
        # Features per layer. We have 5 layers in encoder and decoder
        # There is a sixth item here right before turning back into 1
        features=tuple(m["features"]),
        act=("relu", {"inplace": True}),
        # using batch norm. no need for dropout
        norm="batch",
        dropout=0,
        upsample="deconv",
    )