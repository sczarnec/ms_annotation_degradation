import torch
from monai.networks.nets import BasicUNet

from msann.config import params


# NOTE: some notes on our structure here:
# Overall, we based this project is addressing a gap in Gaj et al (2025) on SSTL
# Since there are tons of ways we can set up a U-Net, we defaulted most of the decisions to that paper
# In and out channels are the same (although we only use the MRI images and no supplemental channels due to availability)
# We have the same features and layer counts
# We use relu and batch normalization (no drop out) like the paper
# Unlike the paper, deconv was chosen for upsampling. Overall, research suggested it was the best and not too much more complex than other methods
# Learning rates are the same at 1e-3
# ReLU activation the same
# Epoch length could change based on how well it converges
# Around the same 7.8m parameter mark
#
# Overall: the goal of this paper was not to test architecture features
# Instead, it was to use a standard, validated model architecture as a constant and test annotation degradations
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