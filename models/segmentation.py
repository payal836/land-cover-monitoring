"""
models/segmentation.py — Semantic Segmentation Models
=====================================================
Option A: Custom U-Net Architecture (PyTorch implementation)
Option B: DeepLabV3 with Pre-trained ResNet-50 backbone.
"""

import torch
import torch.nn as nn
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
from torchvision.models.segmentation.deeplabv3 import DeepLabHead

# ────────────────────────────────────────────────────────────────────────
# Option A: Custom U-Net Architecture
# ────────────────────────────────────────────────────────────────────────

class DoubleConv(nn.Module):
    """(Convolution => [BN] => ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """
    Standard U-Net for dense pixel-wise classification.
    Ideal for irregular boundary mapping in land-cover tasks.
    """
    def __init__(self, in_channels=3, out_classes=4):
        super().__init__()
        
        # Encoder (Downsampling)
        self.down1 = DoubleConv(in_channels, 64)
        self.down2 = DoubleConv(64, 128)
        self.down3 = DoubleConv(128, 256)
        self.down4 = DoubleConv(256, 512)
        self.maxpool = nn.MaxPool2d(2)

        # Decoder (Upsampling)
        self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(512, 256)
        
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(256, 128)
        
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(128, 64)

        # Final Classifier Head
        self.outc = nn.Conv2d(64, out_classes, kernel_size=1)

    def forward(self, x):
        # Encoder
        x1 = self.down1(x)
        x2 = self.down2(self.maxpool(x1))
        x3 = self.down3(self.maxpool(x2))
        x4 = self.down4(self.maxpool(x3))

        # Decoder with skip connections
        x = self.up1(x4)
        x = torch.cat([x, x3], dim=1) # Skip connection
        x = self.conv1(x)

        x = self.up2(x)
        x = torch.cat([x, x2], dim=1) # Skip connection
        x = self.conv2(x)

        x = self.up3(x)
        x = torch.cat([x, x1], dim=1) # Skip connection
        x = self.conv3(x)

        logits = self.outc(x)
        return logits


# ────────────────────────────────────────────────────────────────────────
# Option B: DeepLabV3 (ResNet Backbone)
# ────────────────────────────────────────────────────────────────────────

def get_segmentation_model(model_type='deeplabv3', num_classes=4):
    """
    Returns a ready-to-train Semantic Segmentation model for land cover tasks.

    Args:
        model_type: 'deeplabv3' or 'unet'
        num_classes: Number of final prediction classes
    """
    if model_type == 'unet':
        return UNet(in_channels=3, out_classes=num_classes)
        
    elif model_type == 'deeplabv3':
        # Load torchvision's powerful pretrained Feature Extractor (ResNet50)
        weights = DeepLabV3_ResNet50_Weights.DEFAULT
        model = deeplabv3_resnet50(weights=weights)
        
        # Replace the final DeepLab classification head 
        # to strictly output our mapped land classes (e.g. 4)
        in_channels = 2048 # ResNet50 bottleneck layer size
        model.classifier = DeepLabHead(in_channels, num_classes)
        
        return model
        
    else:
        raise ValueError(f"Unsupported geometry model: {model_type}")
