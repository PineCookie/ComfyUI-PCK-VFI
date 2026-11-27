# RAFT flow estimator as used by GIMM-VFI-R, split so per-frame features can be reused across pairs.
# References: https://github.com/princeton-vl/RAFT, https://github.com/GSeanCDAT/GIMM-VFI

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.ops

ops = comfy.ops.disable_weight_init


def coords_grid(h, w, device):
    y, x = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32), torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    return torch.stack((x, y)).unsqueeze(0)


def corr_pyramids(fmap0, fmap1, levels=4):
    """All-pairs correlation pyramids for both directions from a single matmul. fmaps are [1, C, h, w]."""
    _, dim, h, w = fmap0.shape
    corr = torch.matmul(fmap0.flatten(2).transpose(1, 2).float() / math.sqrt(dim), fmap1.flatten(2).float())[0]
    pyramids = []
    for c in (corr, corr.t()):
        c = c.reshape(h * w, 1, h, w)
        pyramid = [c]
        for _ in range(levels - 1):
            c = F.avg_pool2d(c, 2, stride=2)
            pyramid.append(c)
        pyramids.append(pyramid)
    return pyramids


def corr_lookup(pyramid, coords, radius=4):
    """Sample (2r+1)^2 windows around coords [B, 2, h, w] from every pyramid level -> [B, levels * (2r+1)^2, h, w]."""
    B, _, h, w = coords.shape
    n = 2 * radius + 1
    d = torch.arange(-radius, radius + 1, device=coords.device, dtype=coords.dtype)
    delta = torch.stack(torch.meshgrid(d, d, indexing="ij"), dim=-1)
    centroid = coords.permute(2, 3, 0, 1).reshape(h * w, B, 1, 1, 2)
    out = []
    for i, corr in enumerate(pyramid):
        H, W = corr.shape[-2:]
        grid = centroid / 2 ** i + delta
        grid = torch.stack((2 * grid[..., 0] / (W - 1) - 1, 2 * grid[..., 1] / (H - 1) - 1), dim=-1)
        sampled = F.grid_sample(corr, grid.reshape(h * w, B * n, n, 2), align_corners=True)
        out.append(sampled.reshape(h, w, B, n * n))
    return torch.cat(out, dim=-1).permute(2, 3, 0, 1)


class ResidualBlock(nn.Module):
    def __init__(self, in_planes, planes, norm, stride=1, device=None, dtype=None, operations=ops):
        super().__init__()
        self.conv1 = operations.Conv2d(in_planes, planes, 3, padding=1, stride=stride, device=device, dtype=dtype)
        self.conv2 = operations.Conv2d(planes, planes, 3, padding=1, device=device, dtype=dtype)
        self.norm1 = norm(planes)
        self.norm2 = norm(planes)
        self.downsample = None
        if stride != 1:
            self.downsample = nn.Sequential(operations.Conv2d(in_planes, planes, 1, stride=stride, device=device, dtype=dtype), norm(planes))

    def forward(self, x):
        y = F.relu(self.norm1(self.conv1(x)))
        y = F.relu(self.norm2(self.conv2(y)))
        if self.downsample is not None:
            x = self.downsample(x)
        return F.relu(x + y)


class BasicEncoder(nn.Module):
    def __init__(self, output_dim, batch_norm, device=None, dtype=None, operations=ops):
        super().__init__()
        if batch_norm:
            def norm(c):
                return operations.BatchNorm2d(c, device=device, dtype=dtype)
        else:
            norm = nn.InstanceNorm2d
        self.conv1 = operations.Conv2d(3, 64, 7, stride=2, padding=3, device=device, dtype=dtype)
        self.norm1 = norm(64)
        dims = (64, 64, 96, 128)
        for i in range(3):
            setattr(self, f"layer{i + 1}", nn.Sequential(
                ResidualBlock(dims[i], dims[i + 1], norm, stride=1 if i == 0 else 2, device=device, dtype=dtype, operations=operations),
                ResidualBlock(dims[i + 1], dims[i + 1], norm, device=device, dtype=dtype, operations=operations)))
        self.conv2 = operations.Conv2d(128, output_dim, 1, device=device, dtype=dtype)

    def forward(self, x):
        x = self.layer1(F.relu(self.norm1(self.conv1(x))))
        x4 = self.layer2(x)
        x8 = self.layer3(x4)
        return self.conv2(x8), x4, x8


class BasicMotionEncoder(nn.Module):
    def __init__(self, device=None, dtype=None, operations=ops):
        super().__init__()
        self.convc1 = operations.Conv2d(324, 256, 1, device=device, dtype=dtype)
        self.convc2 = operations.Conv2d(256, 192, 3, padding=1, device=device, dtype=dtype)
        self.convf1 = operations.Conv2d(2, 128, 7, padding=3, device=device, dtype=dtype)
        self.convf2 = operations.Conv2d(128, 64, 3, padding=1, device=device, dtype=dtype)
        self.conv = operations.Conv2d(256, 126, 3, padding=1, device=device, dtype=dtype)

    def forward(self, flow, corr):
        cor = F.relu(self.convc2(F.relu(self.convc1(corr))))
        flo = F.relu(self.convf2(F.relu(self.convf1(flow))))
        return torch.cat([F.relu(self.conv(torch.cat([cor, flo], dim=1))), flow], dim=1)


class SepConvGRU(nn.Module):
    def __init__(self, device=None, dtype=None, operations=ops):
        super().__init__()
        for name in ("convz", "convr", "convq"):
            setattr(self, name + "1", operations.Conv2d(384, 128, (1, 5), padding=(0, 2), device=device, dtype=dtype))
            setattr(self, name + "2", operations.Conv2d(384, 128, (5, 1), padding=(2, 0), device=device, dtype=dtype))

    def forward(self, h, x):
        for convz, convr, convq in ((self.convz1, self.convr1, self.convq1), (self.convz2, self.convr2, self.convq2)):
            hx = torch.cat([h, x], dim=1)
            z = torch.sigmoid(convz(hx))
            r = torch.sigmoid(convr(hx))
            q = torch.tanh(convq(torch.cat([r * h, x], dim=1)))
            h = torch.lerp(h, q, z)
        return h


class FlowHead(nn.Module):
    def __init__(self, device=None, dtype=None, operations=ops):
        super().__init__()
        self.conv1 = operations.Conv2d(128, 256, 3, padding=1, device=device, dtype=dtype)
        self.conv2 = operations.Conv2d(256, 2, 3, padding=1, device=device, dtype=dtype)

    def forward(self, x):
        return self.conv2(F.relu(self.conv1(x)))


class BasicUpdateBlock(nn.Module):
    def __init__(self, device=None, dtype=None, operations=ops):
        super().__init__()
        self.encoder = BasicMotionEncoder(device=device, dtype=dtype, operations=operations)
        self.gru = SepConvGRU(device=device, dtype=dtype, operations=operations)
        self.flow_head = FlowHead(device=device, dtype=dtype, operations=operations)
        self.mask = nn.Sequential(
            operations.Conv2d(128, 256, 3, padding=1, device=device, dtype=dtype),
            nn.ReLU(),
            operations.Conv2d(256, 576, 1, device=device, dtype=dtype))

    def forward(self, net, inp, corr, flow):
        net = self.gru(net, torch.cat([inp, self.encoder(flow, corr)], dim=1))
        return net, self.flow_head(net)


class RAFT(nn.Module):
    def __init__(self, device=None, dtype=None, operations=ops):
        super().__init__()
        self.fnet = BasicEncoder(256, batch_norm=False, device=device, dtype=dtype, operations=operations)
        self.cnet = BasicEncoder(256, batch_norm=True, device=device, dtype=dtype, operations=operations)
        self.update_block = BasicUpdateBlock(device=device, dtype=dtype, operations=operations)

    def upsample_flow(self, flow, mask):
        """Convex upsampling [B, 2, h, w] -> [B, 2, 8h, 8w]."""
        B, _, h, w = flow.shape
        mask = torch.softmax(mask.reshape(B, 1, 9, 8, 8, h, w), dim=2)
        up = F.unfold(8 * flow, (3, 3), padding=1).reshape(B, 2, 9, 1, 1, h, w)
        up = torch.sum(mask * up, dim=2)
        return up.permute(0, 1, 4, 2, 5, 3).reshape(B, 2, 8 * h, 8 * w)

    def forward(self, pyramids, net, inp, iters):
        """Flow for each direction in pyramids; net/inp hold the context features of each direction's source frame."""
        h, w = net.shape[-2:]
        coords0 = coords_grid(h, w, net.device)
        coords1 = coords0.repeat(len(pyramids), 1, 1, 1)
        for _ in range(iters):
            corr = torch.cat([corr_lookup(p, coords1[i:i + 1]) for i, p in enumerate(pyramids)])
            net, delta = self.update_block(net, inp, corr.to(net.dtype), (coords1 - coords0).to(net.dtype))
            coords1 = coords1 + delta
        return self.upsample_flow(coords1 - coords0, 0.25 * self.update_block.mask(net).float())
