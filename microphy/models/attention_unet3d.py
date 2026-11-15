"""3D attention U-Net used by the deterministic (U-Net) baseline.

Input : (B, 2, 27, H, W)  -- Ku reflectivity + Ku-Ka DFR, 27 height levels
Output: (B, 1, 27, H, W)  -- vertical velocity wa (normalised space)
"""

import torch
import torch.nn.functional as F
from torch import nn


class ConvBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=False),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=False),
        )

    def forward(self, x):
        return self.conv(x)


class DownBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = ConvBlock3D(in_channels, out_channels)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x):
        skip = self.conv(x)
        size_info = {"original_size": skip.shape[2:]}
        return self.pool(skip), skip, size_info


class UpBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, attention=False):
        super().__init__()
        self.use_attention = attention
        self.up = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=2, stride=2)
        if self.use_attention:
            self.attention = AttentionBlock3D(out_channels, out_channels, out_channels // 2)
        self.conv = ConvBlock3D(out_channels * 2, out_channels)

    def forward(self, x, skip, size_info):
        x = self._restore_size(self.up(x), size_info)
        if self.use_attention:
            skip = self.attention(x, skip)
        return self.conv(torch.cat([skip, x], dim=1))

    @staticmethod
    def _restore_size(x, size_info):
        target_size = size_info["original_size"]
        if x.shape[2:] == target_size:
            return x
        diffs = [t - c for t, c in zip(target_size, x.shape[2:])]
        if all(d >= 0 for d in diffs):
            d, h, w = diffs
            x = F.pad(x, (0, w, 0, h, 0, d), mode="replicate")
        else:
            x = F.interpolate(x, size=target_size, mode="trilinear", align_corners=True)
        return x


class AttentionBlock3D(nn.Module):
    def __init__(self, F_g, F_l, n_coefficients):
        super().__init__()
        self.W_gate = nn.Sequential(
            nn.Conv3d(F_g, n_coefficients, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm3d(n_coefficients),
        )
        self.W_x = nn.Sequential(
            nn.Conv3d(F_l, n_coefficients, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm3d(n_coefficients),
        )
        self.psi = nn.Sequential(
            nn.Conv3d(n_coefficients, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm3d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=False)

    def forward(self, gate, skip_connection):
        psi = self.psi(self.relu(self.W_gate(gate) + self.W_x(skip_connection)))
        return skip_connection * psi


class AttentionUNet3D(nn.Module):
    def __init__(self, img_ch=2, output_ch=1, base_channels=36):
        super().__init__()
        self.img_ch = img_ch
        self.init_conv = ConvBlock3D(img_ch, base_channels)
        self.down1 = DownBlock3D(base_channels, base_channels * 2)
        self.down2 = DownBlock3D(base_channels * 2, base_channels * 4)
        self.down3 = DownBlock3D(base_channels * 4, base_channels * 8)
        self.bottleneck = ConvBlock3D(base_channels * 8, base_channels * 16)
        self.up3 = UpBlock3D(base_channels * 16, base_channels * 8, attention=False)
        self.up2 = UpBlock3D(base_channels * 8, base_channels * 4, attention=False)
        self.up1 = UpBlock3D(base_channels * 4, base_channels * 2, attention=False)
        self.final_conv = nn.Sequential(
            ConvBlock3D(base_channels * 2, base_channels),
            nn.Conv3d(base_channels, output_ch, kernel_size=1, padding=0, bias=True),
        )

    def forward(self, x):
        input_size = x.shape[2:]
        x1, skip1, si1 = self.down1(self.init_conv(x))
        x2, skip2, si2 = self.down2(x1)
        x3, skip3, si3 = self.down3(x2)
        out = self.final_conv(self.up1(self.up2(self.up3(self.bottleneck(x3), skip3, si3), skip2, si2), skip1, si1))
        if out.shape[2:] != input_size:
            out = F.interpolate(out, size=input_size, mode="trilinear", align_corners=True)
        return out
