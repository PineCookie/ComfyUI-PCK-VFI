# BiM-VFI, inference only. The training-time teacher branch (KDVCF) is dropped; inference uses the uniform BiM (r = t, phi = pi).
# Reference: https://github.com/KAIST-VICLab/BiM-VFI

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.ops

from ..common import PReLU

ops = comfy.ops.disable_weight_init


def padded_size(shape, pyr_level):
    # Keep at least 2x2 pixels for instance normalization at the coarsest level.
    div = 2 ** (pyr_level + 1)
    return tuple(max(-(-size // div), 2) * div for size in shape)


def warp(x, flow):
    """Backward warp with zero padding. Sampling runs in float32, fp16 grids are too coarse for it."""
    H, W = flow.shape[-2:]
    gx = torch.linspace(-1.0, 1.0, W, device=flow.device, dtype=torch.float32)
    gy = torch.linspace(-1.0, 1.0, H, device=flow.device, dtype=torch.float32)
    flow = flow.float()
    grid = torch.stack((gx + flow[:, 0] * (2.0 / (W - 1)), gy[:, None] + flow[:, 1] * (2.0 / (H - 1))), dim=-1)
    return F.grid_sample(x.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=True).to(x.dtype)


def cost_volumes(feat0, feat1, radius=4):
    """Correlation of each map with every offset of the other in a (2r+1)^2 window, zero outside the frame.
    The second volume is the first one read back at the mirrored offset: corr1_d(y) = corr0_-d(y + d)."""
    H, W = feat0.shape[-2:]
    k = 2 * radius + 1
    pad = (radius, radius, radius, radius)
    feat1 = F.pad(feat1, pad)
    corr0 = torch.stack([(feat0 * feat1[:, :, dy:dy + H, dx:dx + W]).sum(1) for dy in range(k) for dx in range(k)], dim=1)
    padded = F.pad(corr0, pad)
    corr1 = torch.stack([padded[:, (k - 1 - dy) * k + k - 1 - dx, dy:dy + H, dx:dx + W] for dy in range(k) for dx in range(k)], dim=1)
    return corr0, corr1


class LayerNorm2d(ops.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ResBlock(nn.Module):
    def __init__(self, ch, kernel_size, device=None, dtype=None, operations=ops):
        super().__init__()
        self.conv1 = operations.Conv2d(ch, ch, kernel_size, padding=kernel_size // 2, device=device, dtype=dtype)
        self.conv2 = operations.Conv2d(ch, ch, kernel_size, padding=kernel_size // 2, device=device, dtype=dtype)

    def forward(self, x):
        return x + self.conv2(F.leaky_relu(self.conv1(x)))


class BasicBlock(nn.Module):
    def __init__(self, ch, device=None, dtype=None, operations=ops):
        super().__init__()
        self.bn1 = nn.InstanceNorm2d(ch)
        self.conv1 = operations.Conv2d(ch, ch, 3, padding=1, device=device, dtype=dtype)
        self.bn2 = nn.InstanceNorm2d(ch)
        self.conv2 = operations.Conv2d(ch, ch, 3, padding=1, device=device, dtype=dtype)

    def forward(self, x):
        out = self.conv2(self.bn2(F.leaky_relu(self.conv1(self.bn1(x)))))
        return F.leaky_relu(out) + x


class ResNetPyramid(nn.Module):
    """Features at 1, 1/2 and 1/4 resolution."""
    def __init__(self, ch, device=None, dtype=None, operations=ops):
        super().__init__()
        self.conv = operations.Conv2d(3, ch, 3, padding=1, device=device, dtype=dtype)
        self.layer0 = nn.Sequential(BasicBlock(ch, device=device, dtype=dtype, operations=operations))
        self.layer1 = nn.Sequential(
            operations.Conv2d(ch, ch * 2, 2, 2, device=device, dtype=dtype),
            BasicBlock(ch * 2, device=device, dtype=dtype, operations=operations))
        self.layer2 = nn.Sequential(
            operations.Conv2d(ch * 2, ch * 4, 2, 2, device=device, dtype=dtype),
            BasicBlock(ch * 4, device=device, dtype=dtype, operations=operations))
        self.conv_last = operations.Conv2d(ch * 4, ch * 4, 3, 1, 1, device=device, dtype=dtype)

    def forward(self, img):
        c0 = self.layer0(self.conv(img))
        c1 = self.layer1(c0)
        return [c0, c1, self.conv_last(self.layer2(c1))]


def conv_prelu(in_ch, out_ch, kernel_size, device=None, dtype=None, operations=ops, **kwargs):
    return [operations.Conv2d(in_ch, out_ch, kernel_size, padding=kwargs.get("padding", kernel_size // 2), stride=kwargs.get("stride", 1), device=device, dtype=dtype),
            PReLU(out_ch, device=device, dtype=dtype)]


class BiMMConv(nn.Module):
    def __init__(self, ch, device=None, dtype=None, operations=ops):
        super().__init__()
        for name in ("conv_FV", "conv_r", "conv_phi"):
            setattr(self, name, nn.Sequential(
                LayerNorm2d(ch, eps=1e-6, device=device, dtype=dtype),
                ResBlock(ch, 1, device=device, dtype=dtype, operations=operations)))


class BiMFN(nn.Module):
    """Bidirectional motion field network: residual flows t->0 and t->1 at 1/4 of the level resolution."""
    def __init__(self, ch, device=None, dtype=None, operations=ops):
        super().__init__()
        kw = dict(device=device, dtype=dtype, operations=operations)
        self.conv_flow = nn.Sequential(*conv_prelu(2, ch * 2, 7, **kw), *conv_prelu(ch * 2, ch * 2, 3, **kw))
        self.conv_occ = nn.Sequential(*conv_prelu(1, ch * 2, 7, **kw), *conv_prelu(ch * 2, ch * 2, 3, **kw))
        self.correlation_dtype = torch.float32
        wide_ops = comfy.ops.manual_cast if operations is ops else operations
        wide = dict(kw, operations=wide_ops)
        self.conv_corr = nn.Sequential(nn.LeakyReLU(0.1), *conv_prelu(81, ch * 2, 1, **wide), *conv_prelu(ch * 2, ch * 2, 3, **wide))
        for name, cin, cout in (("conv0", 18, 12), ("conv1", 12, 8), ("conv2", 8, 6), ("conv3", 6, 6)):
            setattr(self, name, nn.Sequential(*conv_prelu(ch * cin, ch * cout, 1, **wide), wide_ops.Conv2d(ch * cout, ch * cout, 3, padding=1, device=device, dtype=dtype)))
        self.dem = nn.Sequential(*conv_prelu(1, ch * 4, 1, **kw), operations.Conv2d(ch * 4, ch * 6, 1, device=device, dtype=dtype))
        self.aem = nn.Sequential(*conv_prelu(2, ch * 4, 1, **kw), operations.Conv2d(ch * 4, ch * 6, 1, device=device, dtype=dtype))
        self.bim_mconv = BiMMConv(ch * 6, **kw)
        self.conv_out = nn.Sequential(*conv_prelu(ch * 6, ch * 4, 1, **kw), operations.Conv2d(ch * 4, 4, 1, device=device, dtype=dtype))

    def bim_modulation(self, t):
        """The BiM branch only sees the constant (r, phi) map, so it reduces to one per-channel factor per timestep."""
        r = t.reshape(-1, 1, 1, 1)
        phi = torch.full_like(r, math.pi)
        phi = torch.cat([torch.cos(phi), torch.sin(phi)], dim=1)
        mconv = self.bim_mconv
        return 1 + mconv.conv_r(self.dem(r)) * mconv.conv_phi(self.aem(phi))

    def forward(self, feat0, feat1, modulation, last_flow, last_occ):
        dtype = feat0.dtype
        feat0 = warp(feat0, last_flow[:, :2])
        feat1 = warp(feat1, last_flow[:, 2:])
        # Sparse frames can overflow both the dot products and every block up to LayerNorm.
        wide = self.correlation_dtype if dtype == torch.float16 else dtype
        feat0, feat1 = feat0.to(wide), feat1.to(wide)
        corr0, corr1 = cost_volumes(feat0, feat1)
        corr0 = self.conv_corr(corr0)
        corr1 = self.conv_corr(corr1)
        x = torch.cat([corr0, corr1, feat0, feat1, self.conv_flow(last_flow[:, :2].to(dtype)).to(wide),
                       self.conv_flow(last_flow[:, 2:].to(dtype)).to(wide), self.conv_occ(last_occ.to(dtype)).to(wide)], dim=1)
        x = self.conv3[1](self.conv3[0](self.conv2(self.conv1(self.conv0(x)))))
        # the last conv before the norm reaches ~2e5 on real footage, past the fp16 range, so it and the norm run in float32
        conv, norm = self.conv3[2], self.bim_mconv.conv_FV[0]
        x = x.float()
        with comfy.ops.CastBiasWeightContext(conv, x, offloadable=True) as (weight, bias):
            x = F.conv2d(x, weight, bias, padding=1)
        with comfy.ops.CastBiasWeightContext(norm, x, offloadable=True) as (weight, bias):
            x = F.layer_norm(x.permute(0, 2, 3, 1), norm.normalized_shape, weight, bias, norm.eps).permute(0, 3, 1, 2)
        x = self.bim_mconv.conv_FV[1](x.to(dtype)) * modulation
        return last_flow + self.conv_out(x).float()


class CAUN(nn.Module):
    """Content-aware upsampling of the flows from 1/4 to 1/2 and full level resolution."""
    def __init__(self, ch, device=None, dtype=None, operations=ops):
        super().__init__()
        kw = dict(device=device, dtype=dtype, operations=operations)
        self.enc0 = nn.Sequential(*conv_prelu(ch * 8, ch * 4, 3, **kw))
        self.enc1 = nn.Sequential(*conv_prelu(ch * 5, ch * 4, 3, **kw))
        self.enc2 = nn.Sequential(*conv_prelu(ch * 3, ch, 3, **kw))
        self.kernel_x2 = nn.Sequential(*conv_prelu(ch * 4, ch * 2, 3, **kw), operations.Conv2d(ch * 2, 18, 3, padding=1, device=device, dtype=dtype))
        self.kernel_x4 = nn.Sequential(*conv_prelu(ch, ch, 3, **kw), operations.Conv2d(ch, 18, 3, padding=1, device=device, dtype=dtype))

    @staticmethod
    def upsample(flow, mask, factor):
        """Convex combination of each 3x3 neighbourhood. flow [B, 2, h, w] float32, mask [B, 9 * f * f, h, w]."""
        B, _, h, w = flow.shape
        mask = torch.softmax(mask.float().reshape(B, 1, 9, factor, factor, h, w), dim=2)
        up = F.unfold(F.pad(flow * factor, (1, 1, 1, 1), mode="replicate"), (3, 3)).reshape(B, 2, 9, 1, 1, h, w)
        return torch.sum(mask * up, dim=2).permute(0, 1, 4, 2, 5, 3).reshape(B, 2, factor * h, factor * w)

    def forward(self, flow, cfeat0, cfeat1):
        B, _, h, w = flow.shape
        warped = []
        for i in range(3):
            flow_i = F.interpolate(flow * 2 ** i, scale_factor=2 ** i, mode="bilinear") if i else flow
            warped.append((warp(cfeat0[2 - i], flow_i[:, :2]), warp(cfeat1[2 - i], flow_i[:, 2:])))
        x0 = self.enc0(torch.cat(warped[0], dim=1))
        x1 = self.enc1(torch.cat([F.pixel_shuffle(x0, 2), *warped[1]], dim=1))
        x2 = self.enc2(torch.cat([F.pixel_shuffle(x1, 2), *warped[2]], dim=1))
        out = []
        for factor, mask in ((4, self.kernel_x4(x2)), (2, self.kernel_x2(x1))):
            mask = mask.reshape(B, 18, h, factor, w, factor).permute(0, 1, 3, 5, 2, 4)
            out.append(torch.cat([self.upsample(flow[:, :2], mask[:, :9], factor), self.upsample(flow[:, 2:], mask[:, 9:], factor)], dim=1))
        return out + [flow]


class SynthesisNetwork(nn.Module):
    def __init__(self, ch, device=None, dtype=None, operations=ops):
        super().__init__()
        kw = dict(device=device, dtype=dtype, operations=operations)
        self.conv_down1 = nn.Sequential(*conv_prelu(7, ch, 7, **kw), *conv_prelu(ch, ch * 2, 3, **kw))
        self.conv_down2 = nn.Sequential(*conv_prelu(ch * 4, ch * 2, 2, stride=2, padding=0, **kw), *conv_prelu(ch * 2, ch * 2, 3, **kw), *conv_prelu(ch * 2, ch * 2, 3, **kw))
        self.conv_down3 = nn.Sequential(*conv_prelu(ch * 6, ch * 4, 2, stride=2, padding=0, **kw), *conv_prelu(ch * 4, ch * 4, 3, **kw), *conv_prelu(ch * 4, ch * 4, 3, **kw))
        self.conv_up1 = nn.Sequential(
            operations.Conv2d(ch * 12, ch * 8, 3, padding=1, device=device, dtype=dtype), nn.PixelShuffle(2),
            PReLU(ch * 2, device=device, dtype=dtype), *conv_prelu(ch * 2, ch * 2, 3, **kw))
        self.conv_up2 = nn.Sequential(
            operations.Conv2d(ch * 4, ch * 4, 3, padding=1, device=device, dtype=dtype), nn.PixelShuffle(2),
            PReLU(ch, device=device, dtype=dtype), *conv_prelu(ch, ch, 3, **kw))
        self.conv_up3 = nn.Sequential(*conv_prelu(ch * 3, ch * 2, 3, **kw), *conv_prelu(ch * 2, ch * 2, 3, **kw))
        self.conv_out = operations.Conv2d(ch * 2, 4, 3, padding=1, device=device, dtype=dtype)

    def forward(self, img0, img1, cfeat0, cfeat1, flows, occ):
        """Returns the frame (in normalized image space, float32) and the occlusion logits."""
        dtype = cfeat0[0].dtype
        warped0 = warp(img0, flows[0][:, :2])
        warped1 = warp(img1, flows[0][:, 2:])
        s0 = self.conv_down1(torch.cat([warped0, warped1, occ.to(dtype)], dim=1))
        s1 = self.conv_down2(torch.cat([s0, warp(cfeat0[0], flows[0][:, :2]), warp(cfeat1[0], flows[0][:, 2:])], dim=1))
        s2 = self.conv_down3(torch.cat([s1, warp(cfeat0[1], flows[1][:, :2]), warp(cfeat1[1], flows[1][:, 2:])], dim=1))
        x = self.conv_up1(torch.cat([s2, warp(cfeat0[2], flows[2][:, :2]), warp(cfeat1[2], flows[2][:, 2:])], dim=1))
        x = self.conv_up3(torch.cat([self.conv_up2(torch.cat([x, s1], dim=1)), s0], dim=1))
        refine = self.conv_out(x).float()
        occ = occ + refine[:, 3:]
        return torch.lerp(warped1.float(), warped0.float(), torch.sigmoid(occ)) + refine[:, :3], occ


class BiMVFI(nn.Module):
    def __init__(self, ch=32, device=None, dtype=None, operations=ops):
        super().__init__()
        kw = dict(device=device, dtype=dtype, operations=operations)
        self.mfe = ResNetPyramid(ch, **kw)
        self.cfe = ResNetPyramid(ch, **kw)
        self.bimfn = BiMFN(ch, **kw)
        self.caun = CAUN(ch, **kw)
        self.sn = SynthesisNetwork(ch, **kw)

    def get_dtype(self):
        return self.mfe.conv.weight.dtype

    def memory_used_forward(self, shape, dtype, pyr_level):
        """Budget for padded activations, including extra workspace for FP32 correlations on FP16 devices."""
        h, w = padded_size(shape, pyr_level)
        bytes_per_pixel = 750 * dtype.itemsize
        if dtype == torch.float16 and self.bimfn.correlation_dtype == torch.float32:
            bytes_per_pixel = 1900
        return bytes_per_pixel * h * w

    def encode_pair(self, img0, img1, pyr_level):
        """Everything that does not depend on the timestep. img0/img1 are [1, 3, H, W] float32 in [0, 1]."""
        mean0, mean1 = img0.mean(), img1.mean()
        mean = (mean0 + mean1) / 2
        std = ((img0.var(unbiased=False) + (mean - mean0) ** 2 + img1.var(unbiased=False) + (mean - mean1) ** 2) / 2).sqrt() + 1e-7
        return self._encode_frame(img0, pyr_level, mean, std), self._encode_frame(img1, pyr_level, mean, std)

    def encode_frame(self, img, pyr_level):
        """Independent statistics allow this frame to be reused in both adjacent pairs."""
        return self._encode_frame(img, pyr_level, img.mean(), img.std(unbiased=False) + 1e-7)

    def _encode_frame(self, img, pyr_level, mean, std):
        H, W = img.shape[-2:]
        pad_h, pad_w = padded_size((H, W), pyr_level)
        img = F.pad((img - mean) / std, (0, pad_w - W, 0, pad_h - H))
        dtype = self.get_dtype()
        levels = []
        for level in range(pyr_level):
            x = img
            if level:
                x = F.interpolate(img, scale_factor=0.5 ** level, mode="bilinear", align_corners=False, antialias=True)
            x = x.to(dtype)
            levels.append({"img": x, "motion": self.mfe(x)[2], "context": self.cfe(x)})
        return {"levels": levels, "mean": mean, "std": std, "size": (H, W)}

    def forward(self, pair, t):
        """Frame at timestep t ([1] float32 tensor), [1, 3, H, W] float32 in [0, 1]."""
        left, right = pair
        coarsest = left["levels"][-1]["motion"]
        modulation = self.bimfn.bim_modulation(t.to(coarsest.dtype))
        h, w = coarsest.shape[-2:]
        flow = torch.zeros((1, 4, h, w), device=t.device, dtype=torch.float32)
        occ = torch.zeros((1, 1, h, w), device=t.device, dtype=torch.float32)
        for i, (a, b) in enumerate(zip(reversed(left["levels"]), reversed(right["levels"]))):
            if i:
                flow = F.interpolate(flow, scale_factor=0.5, mode="bilinear", align_corners=False) * 0.5
                occ = F.interpolate(occ, scale_factor=0.5, mode="bilinear", align_corners=False)
            flow = self.bimfn(a["motion"], b["motion"], modulation, flow, occ)
            flows = self.caun(flow, a["context"], b["context"])
            img, occ = self.sn(a["img"], b["img"], a["context"], b["context"], flows,
                               F.interpolate(occ, scale_factor=4, mode="bilinear"))
            flow = flows[0]
        H, W = left["size"]
        # Joint normalization gives identical endpoints. For independent frames,
        # interpolate brightness and contrast at the requested timestep.
        mean = torch.lerp(left["mean"], right["mean"], t)
        std = torch.lerp(left["std"], right["std"], t)
        return (img[:, :, :H, :W] * std + mean).clamp(0.0, 1.0)
