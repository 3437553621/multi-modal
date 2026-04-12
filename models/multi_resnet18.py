import torch
import torch.nn as nn
import torchvision.models as models

class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x shape: [batch, channel] (因为你已经在 forward 里 flatten 过了)
        # 增加一个维度变为 [batch, channel, 1] 以适配 AdaptiveAvgPool1d
        # 但其实针对 Linear 层输入，直接用 [batch, channel] 即可，稍微改写一下
        b, c = x.size()
        y = self.fc(x).view(b, c)
        return x * y
class MultiModalNet(nn.Module):
    def __init__(self, num_classes=13):
        super().__init__()

        # =================================================================
        # 1. RGB 模态：使用 ConvNeXt-Tiny
        # =================================================================
        try:
            self.rgb_backbone = models.convnext_tiny(weights='IMAGENET1K_V1')
            rgb_dim = 768
            self.rgb_backbone.classifier = nn.Identity()
        except:
            print("Warning: ConvNeXt not found, falling back to EfficientNet-B0")
            self.rgb_backbone = models.efficientnet_b0(weights='IMAGENET1K_V1')
            rgb_dim = 1280
            self.rgb_backbone.classifier = nn.Identity()

        # =================================================================
        # 2. Depth 模态：使用 ResNet34
        # =================================================================
        self.depth_backbone = models.resnet34(weights='IMAGENET1K_V1')
        depth_dim = 512
        self.depth_backbone.fc = nn.Identity()

        # =================================================================
        # 3. IR 模态：使用 ResNet18
        # =================================================================
        self.ir_backbone = models.resnet18(weights='IMAGENET1K_V1')
        ir_dim = 512
        self.ir_backbone.fc = nn.Identity()

        # =================================================================
        # 4. 融合分类头
        # =================================================================
        total_dim = rgb_dim + depth_dim + ir_dim

        self.se_block = SEBlock(total_dim)

        print(f"Model Initialized: RGB({rgb_dim}) + Depth({depth_dim}) + IR({ir_dim}) -> Total({total_dim})")

        self.classifier = nn.Sequential(
            nn.Linear(total_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.SiLU(),
            nn.Dropout(p=0.5),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x_color, x_depth, x_ir):
        # 1. 提取特征
        f_c = self.rgb_backbone(x_color)
        f_d = self.depth_backbone(x_depth)
        f_ir = self.ir_backbone(x_ir)

        # 2. 【关键修复】强制展平所有特征为 2D (Batch, Channels)
        # ConvNeXt 输出是 4D (N, C, 1, 1)，ResNet 是 2D (N, C)
        # 使用 flatten(1) 可以把后面多余的维度都压扁
        if f_c.dim() > 2:
            f_c = f_c.flatten(1)
        if f_d.dim() > 2:
            f_d = f_d.flatten(1)
        if f_ir.dim() > 2:
            f_ir = f_ir.flatten(1)

        # 3. 拼接
        f_cat = torch.cat([f_c, f_d, f_ir], dim=1)
        f_cat = self.se_block(f_cat)
        # 4. 分类
        out = self.classifier(f_cat)
        return out