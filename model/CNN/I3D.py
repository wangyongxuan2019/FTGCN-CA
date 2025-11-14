# i3d_like_r3d.py
import torch
import torch.nn as nn
import torchvision.models.video as video_models


class Model(nn.Module):
    def __init__(self, num_class: int,
                 in_channels: int = 3,
                 weights=None,
                 num_point: int = 14,
                 num_person: int = 1):
        """
        num_class: 分类数
        in_channels: 输入通道 (通常 C=3)
        weights: 是否加载 torchvision 的预训练 (注意: video weights 权重通常是 Kinetics)
        """
        super().__init__()
        self.in_channels = in_channels

        # 使用 torchvision 的 r3d_18（3D ResNet-18）
        self.backbone = video_models.r3d_18(weights=weights)

        # 修改首层 conv1 的输入通道（原始为3）
        if in_channels != 3:
            old_conv = self.backbone.stem[0]  # 在 r3d_18 中首层通常放在 stem[0]
            new_conv = nn.Conv3d(in_channels,
                                 old_conv.out_channels,
                                 kernel_size=old_conv.kernel_size,
                                 stride=old_conv.stride,
                                 padding=old_conv.padding,
                                 bias=(old_conv.bias is not None))
            # 简单权重适配：均值/复制
            with torch.no_grad():
                if in_channels > 3:
                    w_mean = old_conv.weight.mean(dim=1, keepdim=True)
                    new_conv.weight[:] = w_mean.repeat(1, in_channels, 1, 1, 1)
                else:
                    new_conv.weight[:, :in_channels, ...] = old_conv.weight[:, :in_channels, ...]
            self.backbone.stem[0] = new_conv

        # 替换分类头
        in_feat = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_feat, num_class)

    def forward(self, x):
        # x: (N, C, T, V, M)
        # x: (N, C, T, H, W)
        return self.backbone(x)


if __name__ == '__main__':
    net = Model(num_class=3, weights=video_models.R3D_18_Weights.KINETICS400_V1)
    x = torch.randn(10, 3, 100, 14, 1) # (N, C, T, V, M)
    y = net(x)
    print(y.size())
