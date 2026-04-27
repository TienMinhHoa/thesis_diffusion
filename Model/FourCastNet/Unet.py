import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    Conv(3x3)->BN->ReLU -> Conv(3x3)->BN->ReLU, giữ nguyên HxW (padding=1)
    """
    def __init__(self, in_ch, out_ch, mid_ch=None):
        super().__init__()
        if mid_ch is None:
            mid_ch = out_ch
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    """MaxPool 2x2 rồi DoubleConv"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch)
        )

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    """
    Upsample x2 (bilinear) rồi concat với skip, sau đó DoubleConv.
    Có xử lý pad để khớp kích thước khi concat.
    """
    def __init__(self, in_ch, out_ch, bilinear=True):
        super().__init__()
        self.bilinear = bilinear
        if bilinear:
            # khi dùng bilinear, số kênh không đổi sau upsample
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            # dùng mid_ch để giảm tham số một chút
            self.conv = DoubleConv(in_ch, out_ch, mid_ch=in_ch // 2)
        else:
            # transpose conv giảm kênh còn một nửa
            self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # pad x để khớp với skip (phòng trường hợp lệch 1 px do chia lẻ)
        diffY = skip.size(2) - x.size(2)
        diffX = skip.size(3) - x.size(3)
        if diffX != 0 or diffY != 0:
            x = F.pad(x, [diffX // 2, diffX - diffX // 2,
                          diffY // 2, diffY - diffY // 2])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """
    UNet cho segmentation/regression 2D.
    - in_channels=26
    - out_channels=6
    - features mặc định: 64-128-256-512-1024 (depth=4 downsample)
    """
    def __init__(self, in_channels=26, out_channels=6, base_ch=64, bilinear=True):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch*2, base_ch*4, base_ch*8
        factor = 2 if bilinear else 1  # nếu bilinear, tầng đáy giảm kênh 1/2 trong DoubleConv

        self.inc = DoubleConv(in_channels, c1)
        self.down1 = Down(c1, c2)
        self.down2 = Down(c2, c3)
        self.down3 = Down(c3, c4)
        self.down4 = Down(c4, c4*2 // factor)  # đáy: 512->1024 (hoặc 512 nếu bilinear factor=2)

        self.up1 = Up(c4*2, c4 // factor, bilinear=bilinear)  # (1024)->512, concat với 512 => in_ch=1024
        self.up2 = Up(c4,      c3 // factor, bilinear=bilinear)  # (512)->256 ...
        self.up3 = Up(c3,      c2 // factor, bilinear=bilinear)  # (256)->128 ...
        self.up4 = Up(c2,      c1,           bilinear=bilinear)  # (128)->64, concat với 64

        self.outc = OutConv(c1, out_channels)

    def forward(self, x):
        x1 = self.inc(x)     # 480
        x2 = self.down1(x1)  # 240
        x3 = self.down2(x2)  # 120
        x4 = self.down3(x3)  # 60
        x5 = self.down4(x4)  # 30

        x = self.up1(x5, x4) # 60
        x = self.up2(x,  x3) # 120
        x = self.up3(x,  x2) # 240
        x = self.up4(x,  x1) # 480
        logits = self.outc(x)  # [B, 6, 480, 480]
        return logits


if __name__ == "__main__":
    # Kiểm tra nhanh
    model = UNet(in_channels=26, out_channels=6, base_ch=64, bilinear=True)
    x = torch.randn(1, 26, 480, 480)
    y = model(x)
    print("Output shape:", y.shape)  # mong đợi: [1, 6, 480, 480]
