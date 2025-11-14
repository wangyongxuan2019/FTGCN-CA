# resnet_skeleton.py
import torch
import torch.nn as nn
import torchvision.models as models

class Model(nn.Module):
    def __init__(self, num_class: int,
                 in_channels: int = 3,
                 num_person: int = 1,
                 num_point: int = 14,
                 num_frames: int = 100,
                 drop_out: float = 0.5,
                 weights=models.ResNet18_Weights.IMAGENET1K_V1):
        """
        改进的骨骼识别ResNet模型

        Args:
            num_class: 分类数
            in_channels: 输入通道数 (通常C=3, 代表x,y,confidence)
            num_person: 人数
            num_point: 关节点数
            num_frames: 时间帧数
            drop_out: dropout概率
            weights: 预训练权重
        """
        super().__init__()
        self.num_class = num_class
        self.num_point = num_point
        self.in_channels = in_channels

        # 方案1: 将骨骼序列转换为伪图像
        self.backbone = models.resnet18(weights=weights)

        # 修改第一层以接受C*M通道（每个人的所有通道）
        input_channels = in_channels * num_person
        old_conv = self.backbone.conv1
        self.backbone.conv1 = nn.Conv2d(
            input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )

        # 权重初始化：使用预训练权重的平均值
        if weights is not None:
            with torch.no_grad():
                # 对每个输出通道，平均原始3通道权重并复制
                weight = old_conv.weight.data.mean(dim=1, keepdim=True)
                self.backbone.conv1.weight.data = weight.repeat(1, input_channels, 1, 1) / input_channels

        # 在输入前增加空间上采样层，将(T, V)扩展到更大尺寸
        # 使用转置卷积或插值
        self.spatial_upsample = nn.Sequential(
            nn.Upsample(size=(56, 56), mode='bilinear', align_corners=False),
            nn.Conv2d(input_channels, input_channels, 3, padding=1),
            nn.BatchNorm2d(input_channels),
            nn.ReLU(inplace=True)
        )

        # 替换最终全连接层
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        # 添加自定义分类头
        self.classifier = nn.Sequential(
            nn.Dropout(drop_out),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(drop_out / 2),
            nn.Linear(512, num_class)
        )

    def forward(self, x):
        N, C, T, V, M = x.size()

        # 合并人的维度到通道: (N, C*M, T, V)
        x = x.permute(0, 1, 4, 2, 3).contiguous()  # (N, C, M, T, V)
        x = x.view(N, C * M, T, V)

        # 空间上采样: (N, C*M, T, V) -> (N, C*M, 56, 56)
        x = self.spatial_upsample(x)

        # ResNet特征提取
        x = self.backbone(x)  # (N, in_features)

        # 分类
        out = self.classifier(x)  # (N, num_class)

        return out

if __name__ == '__main__':
    net = Model(num_class=6, num_person=1)
    # 生成随机输入
    x = torch.randn(10, 3, 100, 14, 1)  # (N, C, T, V, M)
    print(net(x).shape)  # 输出: (1, 3)
