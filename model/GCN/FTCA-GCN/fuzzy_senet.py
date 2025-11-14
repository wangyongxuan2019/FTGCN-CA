import math

import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable

from model.SENet import SEAttention
import torch.nn.init as init


def import_class(name):
    components = name.split('.')
    mod = __import__(components[0])
    for comp in components[1:]:
        mod = getattr(mod, comp)
    return mod


def conv_branch_init(conv, branches):
    weight = conv.weight
    n = weight.size(0)
    k1 = weight.size(1)
    k2 = weight.size(2)
    nn.init.normal_(weight, 0, math.sqrt(2. / (n * k1 * k2 * branches)))
    nn.init.constant_(conv.bias, 0)


def conv_init(conv):
    if conv.weight is not None:
        nn.init.kaiming_normal_(conv.weight, mode='fan_out')
    if conv.bias is not None:
        nn.init.constant_(conv.bias, 0)


def bn_init(bn, scale):
    nn.init.constant_(bn.weight, scale)
    nn.init.constant_(bn.bias, 0)


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        if hasattr(m, 'weight'):
            nn.init.kaiming_normal_(m.weight, mode='fan_out')
        if hasattr(m, 'bias') and m.bias is not None and isinstance(m.bias, torch.Tensor):
            nn.init.constant_(m.bias, 0)
    elif classname.find('BatchNorm') != -1:
        if hasattr(m, 'weight') and m.weight is not None:
            m.weight.data.normal_(1.0, 0.02)
        if hasattr(m, 'bias') and m.bias is not None:
            m.bias.data.fill_(0)


class TemporalConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1):
        super(TemporalConv, self).__init__()
        pad = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, 1),
            padding=(pad, 0),
            stride=(stride, 1),
            dilation=(dilation, 1))

        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x


class MultiScale_TemporalConv(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 factor=5,
                 kernel_size=3,
                 stride=1,
                 dilations=[1, 2, 3, 4],
                 residual=True,
                 residual_kernel_size=1):

        super().__init__()
        assert out_channels % (len(dilations) + 2) == 0, '# out channels should be multiples of # branches'

        # Multiple branches of temporal convolution
        self.num_branches = len(dilations) + 2
        branch_channels = out_channels // self.num_branches
        if type(kernel_size) == list:
            assert len(kernel_size) == len(dilations)
        else:
            kernel_size = [kernel_size] * len(dilations)
        # Temporal Convolution branches
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    branch_channels,
                    kernel_size=1,
                    padding=0),
                nn.BatchNorm2d(branch_channels),
                nn.ReLU(inplace=True),
                TemporalConv(
                    branch_channels,
                    branch_channels,
                    kernel_size=ks,
                    stride=stride,
                    dilation=dilation),
            )
            for ks, dilation in zip(kernel_size, dilations)
        ])

        # Additional Max & 1x1 branch
        self.branches.append(nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, padding=0),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(3, 1), stride=(stride, 1), padding=(1, 0)),
            nn.BatchNorm2d(branch_channels)  # 为什么还要加bn
        ))

        self.branches.append(nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, padding=0, stride=(stride, 1)),
            nn.BatchNorm2d(branch_channels)
        ))

        # Residual connection
        if not residual:
            self.residual = lambda x: 0
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = TemporalConv(in_channels, out_channels, kernel_size=residual_kernel_size, stride=stride)

        # initialize
        self.apply(weights_init)

    def forward(self, x):
        # Input dim: (N,C,T,V)
        res = self.residual(x)
        branch_outs = []
        for tempconv in self.branches:
            out = tempconv(x)
            branch_outs.append(out)

        out = torch.cat(branch_outs, dim=1)
        out += res
        return out


import torch.nn.functional as F


class CTRGC(nn.Module):
    def __init__(self, in_channels, out_channels, rel_reduction=8, mid_reduction=1):
        super(CTRGC, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if in_channels == 3 or in_channels == 9:
            self.rel_channels = 8
            self.mid_channels = 16
        else:
            self.rel_channels = in_channels // rel_reduction
            self.mid_channels = in_channels // mid_reduction
        self.conv1 = nn.Conv2d(self.in_channels, self.rel_channels, kernel_size=1)
        self.conv2 = nn.Conv2d(self.in_channels, self.rel_channels, kernel_size=1)
        self.conv3 = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1)
        self.conv4 = nn.Conv2d(self.rel_channels, self.out_channels, kernel_size=1)
        self.tanh = nn.Tanh()

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)

    def forward(self, x, A=None, alpha=1):
        x1, x2, x3 = self.conv1(x).mean(-2), self.conv2(x).mean(-2), self.conv3(x)
        x1 = self.tanh(x1.unsqueeze(-1) - x2.unsqueeze(-2))
        x1 = self.conv4(x1) * alpha + (A.unsqueeze(0).unsqueeze(0) if A is not None else 0)  # N,C,V,V
        x1 = torch.einsum('ncuv,nctv->nctu', x1, x3)
        return x1


class unit_tcn(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=9, stride=1):
        super(unit_tcn, self).__init__()
        pad = int((kernel_size - 1) / 2)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=(kernel_size, 1), padding=(pad, 0),
                              stride=(stride, 1))

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        conv_init(self.conv)
        bn_init(self.bn, 1)

    def forward(self, x):
        x = self.bn(self.conv(x))
        return x


class unit_gcn(nn.Module):
    def __init__(self, in_channels, out_channels, A, coff_embedding=4, adaptive=True, residual=True):
        super(unit_gcn, self).__init__()
        inter_channels = out_channels // coff_embedding
        self.inter_c = inter_channels
        self.out_c = out_channels
        self.in_c = in_channels
        self.adaptive = adaptive
        self.num_subset = A.shape[0]
        self.convs = nn.ModuleList()

        for i in range(self.num_subset):
            self.convs.append(CTRGC(in_channels, out_channels))

        if residual:
            if in_channels != out_channels:
                self.down = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 1),
                    nn.BatchNorm2d(out_channels)
                )
            else:
                self.down = lambda x: x
        else:
            self.down = lambda x: 0
        if self.adaptive:
            self.PA = nn.Parameter(torch.from_numpy(A.astype(np.float32)))
        else:
            self.A = Variable(torch.from_numpy(A.astype(np.float32)), requires_grad=False)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.bn = nn.BatchNorm2d(out_channels)
        self.soft = nn.Softmax(-2)
        self.relu = nn.ReLU(inplace=True)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)
        bn_init(self.bn, 1e-6)

    def forward(self, x):
        y = None
        if self.adaptive:
            A = self.PA
        else:
            A = self.A.cuda(x.get_device())
        for i in range(self.num_subset):
            z = self.convs[i](x, A[i], self.alpha)
            y = z + y if y is not None else z
        y = self.bn(y)
        y += self.down(x)
        y = self.relu(y)

        return y


class TCN_GCN_unit(nn.Module):
    def __init__(self, in_channels, out_channels, A, stride=1, residual=True, adaptive=True,
                 kernel_size=5,
                 dilations=[1, 2],
                 use_channel_attention=False,
                 num_frame=128,
                 fuzzy=False,
                 learnable=True):
        super(TCN_GCN_unit, self).__init__()
        self.gcn1 = unit_gcn(in_channels, out_channels, A, adaptive=adaptive)
        self.tcn1 = MultiScale_TemporalConv(out_channels, out_channels, kernel_size=kernel_size,
                                            stride=stride,
                                            dilations=dilations,
                                            residual=False)
        if fuzzy:
            self.fuzzy = GlobalFuzzy(num_frame, learnable)
            #self.fuzzy = ChannelAwareFuzzy(num_frame, in_channels, learnable)
        else:
            self.fuzzy = lambda x: x

        if use_channel_attention:
            self.senet = SEAttention(out_channels, 8)
            self.senet.init_weights()
        else:
            self.senet = lambda x: x

        self.relu = nn.ReLU(inplace=True)
        if not residual:
            self.residual = lambda x: 0

        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = unit_tcn(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x):
        y = self.fuzzy(x)
        y = self.senet(self.tcn1(self.gcn1(y))) + self.residual(x)
        y = self.relu(y)
        return y


class Model(nn.Module):
    def __init__(self, num_class=60,
                 num_point=25,
                 num_person=1,
                 graph='graph.tennis.Graph',
                 graph_args={'labeling_mode': 'spatial'},
                 in_channels=3,
                 drop_out=0,
                 adaptive=True,
                 use_channel_attention=True,
                 num_frame=256,
                 learnable=True,
                 base_channel=64):

        super(Model, self).__init__()

        self.backbone = ImprovedCTRGCN(num_class, num_point, num_person, graph, graph_args, in_channels,
                                       adaptive, use_channel_attention, num_frame, learnable)

        self.fc = nn.Linear(base_channel * 4, num_class)
        nn.init.normal_(self.fc.weight, 0, math.sqrt(2. / num_class))
        if drop_out:
            self.drop_out = nn.Dropout(drop_out)
        else:
            self.drop_out = lambda x: x

    def forward(self, x):
        if len(x.shape) == 3:
            N, T, VC = x.shape
            x = x.view(N, T, self.num_point, -1).permute(0, 3, 1, 2).contiguous().unsqueeze(-1)
        N, C, T, V, M = x.size()

        x = self.backbone(x)
        # N*M,C,T,V
        c_new = x.size(1)
        x = x.view(N, M, c_new, -1)
        x = x.mean(3).mean(1)
        x = self.drop_out(x)

        return self.fc(x)


class ImprovedCTRGCN(nn.Module):
    def __init__(self, num_class=60,
                 num_point=25,
                 num_person=2,
                 graph='graph.tennis.Graph',
                 graph_args={'labeling_mode': 'spatial'},
                 in_channels=3,
                 adaptive=True,
                 use_channel_attention=True,
                 num_frame=128,
                 learnable=True):
        super(ImprovedCTRGCN, self).__init__()

        if graph is None:
            raise ValueError()
        else:
            Graph = import_class(graph)
            self.graph = Graph(**graph_args)

        A = self.graph.A  # 3,25,25

        self.num_class = num_class
        self.num_point = num_point
        self.data_bn = nn.BatchNorm1d(num_person * in_channels * num_point)

        base_channel = 64
        self.l1 = TCN_GCN_unit(in_channels, base_channel, A, residual=False, adaptive=adaptive,
                               use_channel_attention=use_channel_attention, num_frame=num_frame,
                               fuzzy=True, learnable=learnable)
        self.l2 = TCN_GCN_unit(base_channel, base_channel, A, adaptive=adaptive,
                               use_channel_attention=use_channel_attention, num_frame=num_frame,
                               fuzzy=False, learnable=learnable)
        self.l3 = TCN_GCN_unit(base_channel, base_channel, A, adaptive=adaptive,
                               use_channel_attention=use_channel_attention, num_frame=num_frame,
                               fuzzy=False, learnable=learnable)
        self.l4 = TCN_GCN_unit(base_channel, base_channel, A, adaptive=adaptive,
                               use_channel_attention=use_channel_attention, num_frame=num_frame,
                               fuzzy=False, learnable=learnable)
        self.l5 = TCN_GCN_unit(base_channel, base_channel * 2, A, stride=2, adaptive=adaptive,
                               use_channel_attention=use_channel_attention, num_frame=num_frame,
                               fuzzy=True, learnable=learnable)
        self.l6 = TCN_GCN_unit(base_channel * 2, base_channel * 2, A, adaptive=adaptive,
                               use_channel_attention=use_channel_attention, num_frame=num_frame / 2,
                               fuzzy=False, learnable=learnable)
        self.l7 = TCN_GCN_unit(base_channel * 2, base_channel * 2, A, adaptive=adaptive,
                               use_channel_attention=use_channel_attention, num_frame=num_frame / 2,
                               fuzzy=False, learnable=learnable)
        self.l8 = TCN_GCN_unit(base_channel * 2, base_channel * 4, A, stride=2, adaptive=adaptive,
                               use_channel_attention=use_channel_attention, num_frame=num_frame / 2,
                               fuzzy=False, learnable=learnable)
        self.l9 = TCN_GCN_unit(base_channel * 4, base_channel * 4, A, adaptive=adaptive,
                               use_channel_attention=use_channel_attention, num_frame=num_frame / 4,
                               fuzzy=False, learnable=learnable)
        self.l10 = TCN_GCN_unit(base_channel * 4, base_channel * 4, A, adaptive=adaptive,
                                use_channel_attention=use_channel_attention, num_frame=num_frame / 4,
                                fuzzy=True, learnable=learnable)

        bn_init(self.data_bn, 1)

    def forward(self, x):
        if len(x.shape) == 3:
            N, T, VC = x.shape
            x = x.view(N, T, self.num_point, -1).permute(0, 3, 1, 2).contiguous().unsqueeze(-1)
        N, C, T, V, M = x.size()

        x = x.permute(0, 4, 3, 1, 2).contiguous().view(N, M * V * C, T)
        x = self.data_bn(x)
        x = x.view(N, M, V, C, T).permute(0, 1, 3, 4, 2).contiguous().view(N * M, C, T, V)

        x = self.l1(x)
        x = self.l2(x)
        x = self.l3(x)
        x = self.l4(x)
        x = self.l5(x)
        x = self.l6(x)
        x = self.l7(x)
        x = self.l8(x)
        x = self.l9(x)
        x = self.l10(x)

        return x


class GlobalFuzzy2(nn.Module):
    def __init__(self, T, learnable=True, verbose=False):
        """
        参数:
            T : int 输入序列长度（帧数）
            learnable : bool 是否使边界参数可学习
            verbose : bool 是否打印 a,b,c,d 值用于调试
        """
        super(GlobalFuzzy2, self).__init__()
        self.T = T
        self.verbose = verbose
        self.relu = nn.ReLU(inplace=True)

        # 更合理的初始值设计（引导模糊区域初期覆盖中间帧段）
        self.alpha1 = nn.Parameter(torch.tensor(-4.0), requires_grad=learnable)  # sigmoid ≈ 0.12
        self.alpha2 = nn.Parameter(torch.tensor(0.5), requires_grad=learnable)  # sigmoid ≈ 0.62
        self.alpha3 = nn.Parameter(torch.tensor(1.0), requires_grad=learnable)  # sigmoid ≈ 0.73
        self.alpha4 = nn.Parameter(torch.tensor(0.5), requires_grad=learnable)  # sigmoid ≈ 0.62

        # 缓存时间索引
        self.register_buffer("t", torch.arange(T).float())  # shape: [T]

    def _compute_parameters(self):
        """
        计算模糊函数四个边界 a, b, c, d
        """
        T = self.T
        # sigmoid 限制参数在 (0,1) 区间，累加确保单调性
        a = torch.sigmoid(self.alpha1) * (T / 4)
        b = a + torch.sigmoid(self.alpha2) * (T / 4)
        c = b + torch.sigmoid(self.alpha3) * (T / 2)
        d = c + torch.sigmoid(self.alpha4) * (T / 4)

        if self.verbose:
            print(f"[Fuzzy Boundaries] a={a.item():.2f}, b={b.item():.2f}, c={c.item():.2f}, d={d.item():.2f}")

        return a, b, c, d

    def forward(self, x):
        """
        输入:
            x: Tensor, shape = [B, C, T, V]

        输出:
            加权后的张量, 与输入同形状
        """
        a, b, c, d = self._compute_parameters()
        t = self.t  # shape: [T]

        # 初始化 μ(t)
        mu = torch.zeros_like(t)

        # 分段模糊隶属度函数构造
        mu = torch.where((t >= a) & (t < b), (t - a) / (b - a + 1e-6), mu)
        mu = torch.where((t >= b) & (t <= c), torch.ones_like(mu), mu)
        mu = torch.where((t > c) & (t < d), (d - t) / (d - c + 1e-6), mu)

        # 调整维度用于广播: [1, 1, T, 1]
        mu = mu.view(1, 1, -1, 1)

        # 模糊加权增强（只增强目标区域）
        out = x + self.relu(x * mu)
        return out


class GlobalFuzzy(nn.Module):
    def __init__(self, T, learnable=True, init_ratio=(0.01, 0.04, 0.90, 0.98)):
        """
        参数:
            T : int 输入序列长度（帧数）
            learnable : bool 是否使边界参数可学习
            init_ratio : tuple 初始化比例 (a/T, b/T, c/T, d/T)
        """
        super(GlobalFuzzy, self).__init__()
        self.T = T
        self.relu = nn.ReLU(inplace=True)
        # 初始化比例转换为数值
        a_init = init_ratio[0] * T  # 19.2 17.6201
        b_init = init_ratio[1] * T  # 38.4 35.4595
        c_init = init_ratio[2] * T  # 89.6 83.0510
        d_init = init_ratio[3] * T  # 108.8 100.7532

        # 定义参数
        self.a = nn.Parameter(torch.tensor(a_init), requires_grad=learnable)
        self.b = nn.Parameter(torch.tensor(b_init), requires_grad=learnable)
        self.c = nn.Parameter(torch.tensor(c_init), requires_grad=learnable)
        self.d = nn.Parameter(torch.tensor(d_init), requires_grad=learnable)

        # 时间索引缓存
        self.register_buffer("t", torch.arange(T).float())  # shape: [T]

    def forward(self, x):
        """
        输入:
            x: Tensor, shape = [B, C, T]  (时间维在最后)

        输出:
            加权后的张量, 与输入同形状
        """
        # 获取当前边界
        a, b, c, d = self.a, self.b, self.c, self.d
        t = self.t  # shape: [T]

        # 分段构造模糊隶属度 μ(t)，范围 ∈ [0,1]
        mu = torch.zeros_like(t)
        mu = torch.where((t >= a) & (t < b), (t - a) / (b - a + 1e-6), mu)
        mu = torch.where((t >= b) & (t <= c), torch.ones_like(mu), mu)
        mu = torch.where((t > c) & (t < d), (d - t) / (d - c + 1e-6), mu)

        mu = mu.view(1, 1, -1, 1)
        x = x + self.relu(x * mu)
        return x


class ChannelAwareFuzzy(nn.Module):
    def __init__(self, time_steps, in_channels, learnable, init_ratio=(0.01, 0.04, 0.90, 0.98)):
        super(ChannelAwareFuzzy, self).__init__()
        self.in_channels = in_channels
        self.relu = nn.ReLU(inplace=True)
        # 比例设定
        T = float(time_steps)
        a_base = init_ratio[0] * T
        b_base = init_ratio[1] * T
        c_base = init_ratio[2] * T
        d_base = init_ratio[3] * T

        # 随机化每个通道的初始值（在基准值附近波动）
        self.a = nn.Parameter(torch.empty(in_channels), requires_grad=learnable)
        self.b = nn.Parameter(torch.empty(in_channels), requires_grad=learnable)
        self.c = nn.Parameter(torch.empty(in_channels), requires_grad=learnable)
        self.d = nn.Parameter(torch.empty(in_channels), requires_grad=learnable)

        # 使用均匀分布初始化（例如基准值的±10%范围内）
        init.uniform_(self.a, a_base * 0.9, a_base * 1.1)
        init.uniform_(self.b, b_base * 0.9, b_base * 1.1)
        init.uniform_(self.c, c_base * 0.9, c_base * 1.1)
        init.uniform_(self.d, d_base * 0.9, d_base * 1.1)

        self.register_buffer('t', torch.arange(time_steps).float())  # shape: [1, T]

    def forward(self, x):
        t = self.t.view(1, -1)
        a = self.a.view(-1, 1)
        b = self.b.view(-1, 1)
        c = self.c.view(-1, 1)
        d = self.d.view(-1, 1)
        mu = torch.zeros_like(t).repeat(self.in_channels, 1)
        mu = torch.where((t >= a) & (t < b), (t - a) / (b - a + 1e-6), mu)
        mu = torch.where((t >= b) & (t <= c), torch.ones_like(mu), mu)
        mu = torch.where((t > c) & (t < d), (d - t) / (d - c + 1e-6), mu)
        x = x + self.relu(x * mu.unsqueeze(0).unsqueeze(-1))
        return x  # shape: [C, T]


class ChannelAwareFuzzy2(nn.Module):
    def __init__(self, time_steps, in_channels, learnable=True, verbose=False):
        """
        参数:
            time_steps: int, 序列长度 T
            in_channels: int, 输入通道数 C
            learnable: bool, 是否允许学习模糊边界
            verbose: bool, 是否输出边界值用于调试
        """
        super(ChannelAwareFuzzy2, self).__init__()
        self.T = time_steps
        self.C = in_channels
        self.verbose = verbose
        self.relu = nn.ReLU(inplace=True)

        # 初始化每个通道的模糊边界参数，初值为经验值
        self.alpha1 = nn.Parameter(torch.full((in_channels,), -2.0), requires_grad=learnable)
        self.alpha2 = nn.Parameter(torch.full((in_channels,), 0.5), requires_grad=learnable)
        self.alpha3 = nn.Parameter(torch.full((in_channels,), 1.0), requires_grad=learnable)
        self.alpha4 = nn.Parameter(torch.full((in_channels,), 0.5), requires_grad=learnable)

        # 缓存时间索引 t: shape [T]
        self.register_buffer("t", torch.arange(time_steps).float())  # [T]

    def _compute_parameters(self):
        """
        计算每个通道的模糊边界 a, b, c, d ∈ [C]
        """
        T = self.T
        # sigmoid + scale，确保边界合法并单调递增
        a = torch.sigmoid(self.alpha1) * (T / 4)  # [C]
        b = a + torch.sigmoid(self.alpha2) * (T / 4)  # [C]
        c = b + torch.sigmoid(self.alpha3) * (T / 2)  # [C]
        d = c + torch.sigmoid(self.alpha4) * (T / 4)  # [C]

        if self.verbose:
            print(f"[Fuzzy Bounds] a={a.mean():.2f}, b={b.mean():.2f}, c={c.mean():.2f}, d={d.mean():.2f}")

        return a, b, c, d  # shape: [C]

    def forward(self, x):
        """
        输入:
            x: Tensor, shape = [B, C, T, V]
        输出:
            Tensor, shape = [B, C, T, V]，加权后
        """
        B, C, T, V = x.shape
        assert C == self.C, f"输入通道数 {C} 与初始化不符 {self.C}"

        a, b, c, d = self._compute_parameters()  # [C]
        t = self.t.view(1, 1, T, 1)  # [1, 1, T, 1] for broadcast

        # 扩展边界维度用于广播: [1, C, 1, 1]
        a = a.view(1, C, 1, 1)
        b = b.view(1, C, 1, 1)
        c = c.view(1, C, 1, 1)
        d = d.view(1, C, 1, 1)

        # 构造 μ(t) ∈ [0,1]，每个通道独立
        mu = torch.zeros((1, C, T, 1), device=x.device)  # [1, C, T, 1]
        mu = torch.where((t >= a) & (t < b), (t - a) / (b - a + 1e-6), mu)
        mu = torch.where((t >= b) & (t <= c), torch.ones_like(mu), mu)
        mu = torch.where((t > c) & (t < d), (d - t) / (d - c + 1e-6), mu)

        # 模糊加权
        out = x + self.relu(x * mu)  # 保留原始特征并增强重点帧
        return out


if __name__ == '__main__':
    model = Model(num_class=60,
                  num_point=14,
                  num_person=2,
                  graph='graph.tennis.Graph',
                  graph_args={'labeling_mode': 'spatial'},
                  in_channels=3, drop_out=0.5, adaptive=True, use_channel_attention=True)
    # data shape N, C, T, V, M
    data = torch.randn(2, 3, 128, 14, 2)
    pred = model(data)
    print(pred.shape)
