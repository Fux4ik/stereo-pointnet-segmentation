"""A small sparse-convolutional U-Net for SemanticKITTI segmentation.

Architecture shape mirrors a classic 2D U-Net -- encoder that downsamples
via strided sparse conv, decoder that upsamples via inverse conv, with
skip connections at matching resolutions -- but every conv operates on a
3D sparse tensor (spconv.SparseConvTensor) instead of a dense image.

Two conv types are used, and the distinction matters:
  - SubMConv3d ("submanifold"): output has the SAME active voxel set as the
    input. Cheap, used for feature extraction within a resolution level.
  - SparseConv3d (stride=2): output active set can shrink (encoder,
    downsampling) -- this is the sparse equivalent of a strided conv / pool.
  - SparseInverseConv3d: the decoder counterpart, restores the active set
    of a previous (finer) sparse tensor -- this is what makes skip
    connections between encoder/decoder line up correctly.

Requires: pip install spconv-cuXXX (match your CUDA version), see README.
"""

import torch
import torch.nn as nn

try:
    import spconv.pytorch as spconv
except ImportError as e:
    raise ImportError(
        "spconv is not installed. Install the wheel matching your CUDA "
        "version, e.g. `pip install spconv-cu121`. See README for details."
    ) from e


def conv_block(in_c, out_c, indice_key):
    """SubMConv3d + BatchNorm + ReLU, preserves the active voxel set."""
    return spconv.SparseSequential(
        spconv.SubMConv3d(in_c, out_c, kernel_size=3, padding=1,
                          indice_key=indice_key, bias=False),
        nn.BatchNorm1d(out_c),
        nn.ReLU(inplace=True),
    )


def down_block(in_c, out_c, indice_key):
    """Strided SparseConv3d that halves spatial resolution (encoder downsample)."""
    return spconv.SparseSequential(
        spconv.SparseConv3d(in_c, out_c, kernel_size=3, stride=2, padding=1,
                            indice_key=indice_key, bias=False),
        nn.BatchNorm1d(out_c),
        nn.ReLU(inplace=True),
    )


def up_block(in_c, out_c, indice_key):
    """SparseInverseConv3d that restores the active set from the matching
    down_block (same indice_key), doubling resolution back up."""
    return spconv.SparseSequential(
        spconv.SparseInverseConv3d(in_c, out_c, kernel_size=3,
                                   indice_key=indice_key, bias=False),
        nn.BatchNorm1d(out_c),
        nn.ReLU(inplace=True),
    )


class SparseUNet(nn.Module):
    """4-level sparse U-Net.

    in_channels: input feature dim (1 for intensity-only, matches voxel_dataset)
    num_classes: output classes (20 for SemanticKITTI learning labels)
    spatial_shape: the maximum voxel-grid extent, needed by spconv to size
        its internal hash tables. Must be >= the largest voxel coord you'll
        see; generous default covers a ~150m x 150m x 15m scan at 5cm voxels.
    """

    def __init__(self, in_channels=1, num_classes=20,
                 spatial_shape=(3000, 3000, 300), base_channels=32):
        super().__init__()
        self.spatial_shape = spatial_shape
        c = base_channels

        # Stem: no resolution change, just lift feature dim
        self.stem = conv_block(in_channels, c, "stem")

        # Encoder (4 downsample stages)
        self.enc1 = conv_block(c, c, "enc1")
        self.down1 = down_block(c, c * 2, "down1")

        self.enc2 = conv_block(c * 2, c * 2, "enc2")
        self.down2 = down_block(c * 2, c * 4, "down2")

        self.enc3 = conv_block(c * 4, c * 4, "enc3")
        self.down3 = down_block(c * 4, c * 8, "down3")

        self.bottleneck = conv_block(c * 8, c * 8, "bottleneck")

        # Decoder (mirrors encoder, with skip connections)
        self.up3 = up_block(c * 8, c * 4, "down3")     # matches down3's indice_key
        self.dec3 = conv_block(c * 4 + c * 4, c * 4, "dec3")

        self.up2 = up_block(c * 4, c * 2, "down2")
        self.dec2 = conv_block(c * 2 + c * 2, c * 2, "dec2")

        self.up1 = up_block(c * 2, c, "down1")
        self.dec1 = conv_block(c + c, c, "dec1")

        self.head = nn.Linear(c, num_classes)

    def forward(self, coords, feats, batch_size):
        """
        coords: (N,4) int32 tensor [batch_idx, x, y, z] (see sparse_collate)
        feats:  (N,C) float tensor of per-voxel features
        batch_size: number of scans in this batch
        Returns: (N, num_classes) logits, one row per input voxel (same order).
        """
        x = spconv.SparseConvTensor(feats, coords, self.spatial_shape, batch_size)

        x = self.stem(x)

        e1 = self.enc1(x)
        d1 = self.down1(e1)

        e2 = self.enc2(d1)
        d2 = self.down2(e2)

        e3 = self.enc3(d2)
        d3 = self.down3(e3)

        b = self.bottleneck(d3)

        u3 = self.up3(b)
        u3 = u3.replace_feature(torch.cat([u3.features, e3.features], dim=1))
        u3 = self.dec3(u3)

        u2 = self.up2(u3)
        u2 = u2.replace_feature(torch.cat([u2.features, e2.features], dim=1))
        u2 = self.dec2(u2)

        u1 = self.up1(u2)
        u1 = u1.replace_feature(torch.cat([u1.features, e1.features], dim=1))
        u1 = self.dec1(u1)

        logits = self.head(u1.features)  # (N, num_classes)
        return logits
