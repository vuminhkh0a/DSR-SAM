import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# DG Models (Domain Generalization - Dual Normalization)
# ============================================================

class DomainSpecificBatchNorm2d(nn.Module):
    def __init__(self, num_features, num_domains, eps=1e-5, momentum=0.1, affine=True):
        super().__init__()
        self.bns = nn.ModuleList([
            nn.BatchNorm2d(num_features, eps, momentum, affine)
            for _ in range(num_domains)
        ])

    def forward(self, x, domain_label):
        bs = x.shape[0]
        out = torch.zeros_like(x)
        for d in range(len(self.bns)):
            mask = (domain_label == d)
            if mask.any():
                out[mask] = self.bns[d](x[mask])
        return out

    def get_bn_stats(self):
        means, vars = [], []
        for bn in self.bns:
            means.append(bn.running_mean.clone())
            vars.append(bn.running_var.clone())
        return means, vars


class ConvD_DN(nn.Module):
    def __init__(self, inplanes, planes, num_domains, first=False):
        super().__init__()
        self.first = first
        self.conv1 = nn.Conv2d(inplanes, planes, 3, 1, 1, bias=True)
        self.bn1   = DomainSpecificBatchNorm2d(planes, num_domains)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=True)
        self.bn2   = DomainSpecificBatchNorm2d(planes, num_domains)
        self.conv3 = nn.Conv2d(planes, planes, 3, 1, 1, bias=True)
        self.bn3   = DomainSpecificBatchNorm2d(planes, num_domains)

    def forward(self, x, domain_label):
        if not self.first:
            x = F.max_pool2d(x, 2)
        x = self.bn1(self.conv1(x), domain_label)
        y = F.relu(self.bn2(self.conv2(x), domain_label))
        z = F.relu(self.bn3(self.conv3(y), domain_label))
        return z


class ConvU_DN(nn.Module):
    def __init__(self, planes, num_domains, first=False):
        super().__init__()
        self.first = first
        if not self.first:
            self.conv1 = nn.Conv2d(2 * planes, planes, 3, 1, 1, bias=True)
            self.bn1   = DomainSpecificBatchNorm2d(planes, num_domains)
        self.conv2 = nn.Conv2d(planes, planes // 2, 1, 1, 0, bias=True)
        self.bn2   = DomainSpecificBatchNorm2d(planes // 2, num_domains)
        self.conv3 = nn.Conv2d(planes, planes, 3, 1, 1, bias=True)
        self.bn3   = DomainSpecificBatchNorm2d(planes, num_domains)

    def forward(self, x, prev, domain_label):
        if not self.first:
            x = F.relu(self.bn1(self.conv1(x), domain_label))
        y = F.interpolate(x, scale_factor=2, mode='nearest')
        y = F.relu(self.bn2(self.conv2(y), domain_label))
        y = torch.cat([prev, y], dim=1)
        y = F.relu(self.bn3(self.conv3(y), domain_label))
        return y


class Unet2D_DN(nn.Module):
    def __init__(self, in_channels=3, n=16, num_classes=1, num_domains=3, momentum=0.1):
        super().__init__()

        self.convd1 = ConvD_DN(in_channels,     n, num_domains, first=True)
        self.convd2 = ConvD_DN(n,             2*n, num_domains)
        self.convd3 = ConvD_DN(2*n,           4*n, num_domains)
        self.convd4 = ConvD_DN(4*n,           8*n, num_domains)
        self.convd5 = ConvD_DN(8*n,          16*n, num_domains)

        self.convu4 = ConvU_DN(16*n, num_domains, first=True)
        self.convu3 = ConvU_DN(8*n,  num_domains)
        self.convu2 = ConvU_DN(4*n,  num_domains)
        self.convu1 = ConvU_DN(2*n,  num_domains)

        self.seg1 = nn.Conv2d(2*n, num_classes, 1)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x, domain_label=None):
        batch_size = x.shape[0]
        if domain_label is None:
            domain_label = torch.zeros(batch_size, dtype=torch.long, device=x.device)

        x1 = self.convd1(x, domain_label)
        x2 = self.convd2(x1, domain_label)
        x3 = self.convd3(x2, domain_label)
        x4 = self.convd4(x3, domain_label)
        x5 = self.convd5(x4, domain_label)

        y4 = self.convu4(x5, x4, domain_label)
        y3 = self.convu3(y4, x3, domain_label)
        y2 = self.convu2(y3, x2, domain_label)
        y1 = self.convu1(y2, x1, domain_label)

        out = self.seg1(y1)
        return out
