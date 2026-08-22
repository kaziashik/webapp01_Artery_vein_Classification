"""
Lightweight vessel-constraint net for CPU-friendly A/V training.

Same dual-task idea as VC-Net (paper: vessel branch gates A/V branch)
with a smaller U-Net backbone so DRIVE_AV can train to usable accuracy
without a GPU / 4000-epoch Res2Net schedule.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class VCNetLite(nn.Module):
    """
    Returns:
      av_logits: (N, num_class, H, W)
      vessel:    (N, 1, H, W) probability map in (0,1)
    """

    def __init__(self, in_ch: int = 3, num_class: int = 4, base: int = 32):
        super().__init__()
        f = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc1 = DoubleConv(in_ch, f[0])
        self.enc2 = DoubleConv(f[0], f[1])
        self.enc3 = DoubleConv(f[1], f[2])
        self.enc4 = DoubleConv(f[2], f[3])
        self.bottleneck = DoubleConv(f[3], f[4])
        self.pool = nn.MaxPool2d(2)

        self.up4 = nn.ConvTranspose2d(f[4], f[3], 2, stride=2)
        self.dec4 = DoubleConv(f[4], f[3])
        self.up3 = nn.ConvTranspose2d(f[3], f[2], 2, stride=2)
        self.dec3 = DoubleConv(f[3], f[2])
        self.up2 = nn.ConvTranspose2d(f[2], f[1], 2, stride=2)
        self.dec2 = DoubleConv(f[2], f[1])
        self.up1 = nn.ConvTranspose2d(f[1], f[0], 2, stride=2)
        self.dec1 = DoubleConv(f[1], f[0])

        mid = f[0]
        self.vessel_conv = DoubleConv(mid, mid)
        self.vessel_head = nn.Sequential(
            nn.Conv2d(mid, 1, 1),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.av_conv = DoubleConv(mid, mid)
        self.av_head = nn.Conv2d(mid * 2, num_class, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        if d4.shape[-2:] != e4.shape[-2:]:
            d4 = F.interpolate(d4, size=e4.shape[-2:], mode="bilinear", align_corners=False)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))
        d3 = self.up3(d4)
        if d3.shape[-2:] != e3.shape[-2:]:
            d3 = F.interpolate(d3, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)
        if d2.shape[-2:] != e2.shape[-2:]:
            d2 = F.interpolate(d2, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        if d1.shape[-2:] != e1.shape[-2:]:
            d1 = F.interpolate(d1, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        v_feat = self.vessel_conv(d1)
        vessel = self.vessel_head(v_feat)
        # soft gate like VC-Net: boost near vessel probability mid/high
        gate = (torch.exp(-torch.abs(vessel - 0.5)) - torch.exp(torch.tensor(-0.5, device=x.device))) + 1.0
        av_feat = self.av_conv(d1)
        fused = torch.cat([av_feat, v_feat], dim=1) * gate * vessel
        av_logits = self.av_head(fused)
        return av_logits, vessel * gate
