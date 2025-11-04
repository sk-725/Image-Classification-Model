import math
import torch.nn as nn

class ConvBNReLU(nn.Module):
    def __init__(self, in_c, out_c, k=3, s=1, p=1, drop=0.0):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, s, p, bias=False)
        self.bn   = nn.BatchNorm2d(out_c)
        self.act  = nn.ReLU(inplace=True)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        x = self.conv(x); x = self.bn(x); x = self.act(x); x = self.drop(x)
        return x

class CIFAR100CNN(nn.Module):
    """VGG-ish CNN tuned for 32x32 images."""
    def __init__(self, num_classes=100, dropout=0.2):
        super().__init__()
        self.stem = ConvBNReLU(3, 64)

        self.block1 = nn.Sequential(
            ConvBNReLU(64, 64, drop=dropout),
            ConvBNReLU(64, 64, drop=dropout),
            nn.MaxPool2d(2),  # 32->16
        )
        self.block2 = nn.Sequential(
            ConvBNReLU(64, 128, drop=dropout),
            ConvBNReLU(128,128, drop=dropout),
            nn.MaxPool2d(2),  # 16->8
        )
        self.block3 = nn.Sequential(
            ConvBNReLU(128,256, drop=dropout),
            ConvBNReLU(256,256, drop=dropout),
            ConvBNReLU(256,256, drop=dropout),
            nn.MaxPool2d(2),  # 8->4
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.head(x)
