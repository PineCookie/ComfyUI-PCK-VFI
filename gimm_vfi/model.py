# GIMM-VFI-R (RAFT variant), inference only.
# References: https://github.com/GSeanCDAT/GIMM-VFI, https://github.com/MCG-NKU/AMT, https://github.com/sniklaus/softmax-splatting

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.model_management
import comfy.ops

from ..common import PReLU
from .raft import RAFT, coords_grid, corr_lookup, corr_pyramids

ops = comfy.ops.disable_weight_init


def resize(x, scale_factor):
    return F.interpolate(x, scale_factor=scale_factor, mode="bilinear", align_corners=False)


def warp(x, flow):
    """Backward warp x by a pixel-space flow. Sampling runs in float32, fp16 grids are too coarse for it."""
    H, W = flow.shape[-2:]
    gx = torch.linspace(-1.0, 1.0, W, device=flow.device, dtype=torch.float32)
    gy = torch.linspace(-1.0, 1.0, H, device=flow.device, dtype=torch.float32)
    grid = torch.stack((gx + flow[:, 0] * (2.0 / (W - 1)), gy[:, None] + flow[:, 1] * (2.0 / (H - 1))), dim=-1)
    x = x.float().expand(flow.shape[0], -1, -1, -1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)


def splat(x, flow):
    """Summation splatting: forward warp x [B, C, H, W] along flow [B, 2, H, W] with bilinear weights."""
    B, C, H, W = x.shape
    fx = flow[:, 0] + torch.arange(W, device=flow.device, dtype=flow.dtype)
    fy = flow[:, 1] + torch.arange(H, device=flow.device, dtype=flow.dtype)[:, None]
    x0 = fx.floor()
    y0 = fy.floor()
    x = x.permute(0, 2, 3, 1)
    offset = (torch.arange(B, device=flow.device) * (H * W)).reshape(B, 1, 1)
    out = torch.zeros((B * H * W, C), device=flow.device, dtype=flow.dtype)
    for py in (y0, y0 + 1):
        for px in (x0, x0 + 1):
            weight = (1 - (fx - px).abs()) * (1 - (fy - py).abs())
            weight = weight * ((px >= 0) & (px < W) & (py >= 0) & (py < H))
            index = py.clamp(0, H - 1).long() * W + px.clamp(0, W - 1).long() + offset
            out.index_add_(0, index.reshape(-1), (x * weight.unsqueeze(-1)).reshape(-1, C))
    return out.reshape(B, H, W, C).permute(0, 3, 1, 2)


def convrelu(in_ch, out_ch, kernel_size=3, padding=1, device=None, dtype=None, operations=ops):
    return nn.Sequential(
        operations.Conv2d(in_ch, out_ch, kernel_size, 1, padding, device=device, dtype=dtype),
        PReLU(out_ch, device=device, dtype=dtype))


class LateralBlock(nn.Module):
    def __init__(self, dim, device=None, dtype=None, operations=ops):
        super().__init__()
        self.layers = nn.Sequential(
            operations.Conv2d(dim, dim, 3, 1, 1, device=device, dtype=dtype),
            nn.LeakyReLU(0.1),
            operations.Conv2d(dim, dim, 3, 1, 1, device=device, dtype=dtype))

    def forward(self, x):
        return x + self.layers(x)


class ResBlock(nn.Module):
    def __init__(self, in_ch, side_ch, device=None, dtype=None, operations=ops):
        super().__init__()
        self.side_ch = side_ch
        self.conv1 = convrelu(in_ch, in_ch, device=device, dtype=dtype, operations=operations)
        self.conv2 = convrelu(side_ch, side_ch, device=device, dtype=dtype, operations=operations)
        self.conv3 = convrelu(in_ch, in_ch, device=device, dtype=dtype, operations=operations)
        self.conv4 = convrelu(side_ch, side_ch, device=device, dtype=dtype, operations=operations)
        self.conv5 = operations.Conv2d(in_ch, in_ch, 3, 1, 1, device=device, dtype=dtype)
        self.prelu = PReLU(in_ch, device=device, dtype=dtype)

    def _update_side(self, out, conv):
        side = out[:, -self.side_ch:]
        if not torch.is_grad_enabled() and out.is_contiguous(memory_format=torch.channels_last):
            # This private activation has no other consumers. Keep its layout and
            # avoid rebuilding all 256 channels to replace the last 64.
            side.copy_(conv(side))
            return out
        return torch.cat([out[:, :-self.side_ch], conv(side)], dim=1)

    def forward(self, x):
        out = self._update_side(self.conv1(x), self.conv2)
        out = self._update_side(self.conv3(out), self.conv4)
        out = self.conv5(out)
        return self.prelu(out.add_(x))


class UpdateBlock(nn.Module):
    def __init__(self, half_res, device=None, dtype=None, operations=ops):
        super().__init__()
        self.half_res = half_res
        self.convc1 = operations.Conv2d(648, 256, 1, device=device, dtype=dtype)
        self.convc2 = operations.Conv2d(256, 192, 3, padding=1, device=device, dtype=dtype)
        self.convf1 = operations.Conv2d(4, 128, 7, padding=3, device=device, dtype=dtype)
        self.convf2 = operations.Conv2d(128, 64, 3, padding=1, device=device, dtype=dtype)
        self.conv = operations.Conv2d(256, 188, 3, padding=1, device=device, dtype=dtype)
        self.gru = nn.Sequential(
            operations.Conv2d(320, 192, 3, padding=1, device=device, dtype=dtype),
            nn.LeakyReLU(0.1),
            operations.Conv2d(192, 192, 3, padding=1, device=device, dtype=dtype))
        self.feat_head = nn.Sequential(
            operations.Conv2d(192, 192, 3, padding=1, device=device, dtype=dtype),
            nn.LeakyReLU(0.1),
            operations.Conv2d(192, 128, 3, padding=1, device=device, dtype=dtype))
        self.flow_head = nn.Sequential(
            operations.Conv2d(192, 192, 3, padding=1, device=device, dtype=dtype),
            nn.LeakyReLU(0.1),
            operations.Conv2d(192, 4, 3, padding=1, device=device, dtype=dtype))

    def forward(self, net, flow, corr):
        if self.half_res:
            net = resize(net, 0.5)
        cor = F.leaky_relu(self.convc2(F.leaky_relu(self.convc1(corr), 0.1)), 0.1)
        flo = F.leaky_relu(self.convf2(F.leaky_relu(self.convf1(flow), 0.1)), 0.1)
        inp = F.leaky_relu(self.conv(torch.cat([cor, flo], dim=1)), 0.1)
        out = self.gru(torch.cat([inp, flow, net], dim=1))
        delta_net = self.feat_head(out)
        delta_flow = self.flow_head(out)
        if self.half_res:
            delta_net = resize(delta_net, 2.0)
            delta_flow = 2.0 * resize(delta_flow, 2.0)
        return delta_net, delta_flow


class InitDecoder(nn.Module):
    def __init__(self, device=None, dtype=None, operations=ops):
        super().__init__()
        self.upsample = nn.Sequential(
            nn.PixelShuffle(2),
            convrelu(64, 64, 5, 2, device=device, dtype=dtype, operations=operations),
            convrelu(64, 64, device=device, dtype=dtype, operations=operations),
            convrelu(64, 64, device=device, dtype=dtype, operations=operations),
            convrelu(64, 64, device=device, dtype=dtype, operations=operations),
            convrelu(64, 128, device=device, dtype=dtype, operations=operations),
            operations.Conv2d(128, 128, 1, device=device, dtype=dtype),
            operations.BatchNorm2d(128, device=device, dtype=dtype),
            nn.ReLU())
        self.convblock = nn.Sequential(
            convrelu(272, 128, 1, 0, device=device, dtype=dtype, operations=operations),
            ResBlock(128, 64, device=device, dtype=dtype, operations=operations),
            ResBlock(128, 64, device=device, dtype=dtype, operations=operations),
            ResBlock(128, 64, device=device, dtype=dtype, operations=operations),
            operations.Conv2d(128, 133, 3, 1, 1, device=device, dtype=dtype))

    def forward(self, f0, f1, flow0, flow1, img0, img1):
        dtype = f0.dtype
        B = flow0.shape[0]
        x = torch.cat([
            warp(f0, flow0).to(dtype), warp(f1, flow1).to(dtype), flow0.to(dtype), flow1.to(dtype),
            img0.expand(B, -1, -1, -1), img1.expand(B, -1, -1, -1), warp(img0, flow0).to(dtype), warp(img1, flow1).to(dtype)], dim=1)
        out = self.convblock(x)
        return flow0 + out[:, :2], flow1 + out[:, 2:4], out[:, 4:5], out[:, 5:]


def _decoder_input(features):
    # Concatenate directly in channels-last layout without copying the assembled
    # 273-channel tensor or changing the layout of offloaded model weights.
    if features[0].is_cuda and features[0].dtype == torch.float16:
        return torch.cat([x.movedim(1, -1) for x in features], dim=-1).movedim(-1, 1)
    return torch.cat(features, dim=1)


class FinalDecoder(nn.Module):
    def __init__(self, device=None, dtype=None, operations=ops):
        super().__init__()
        self.upsample = nn.Sequential(
            nn.PixelShuffle(2),
            nn.PixelShuffle(2),
            convrelu(8, 32, 5, 2, device=device, dtype=dtype, operations=operations),
            convrelu(32, 32, device=device, dtype=dtype, operations=operations),
            convrelu(32, 32, device=device, dtype=dtype, operations=operations),
            convrelu(32, 32, device=device, dtype=dtype, operations=operations),
            convrelu(32, 64, device=device, dtype=dtype, operations=operations),
            operations.Conv2d(64, 64, 1, device=device, dtype=dtype),
            operations.BatchNorm2d(64, device=device, dtype=dtype),
            nn.ReLU())
        self.convblock = nn.Sequential(
            convrelu(273, 256, device=device, dtype=dtype, operations=operations),
            ResBlock(256, 64, device=device, dtype=dtype, operations=operations),
            ResBlock(256, 64, device=device, dtype=dtype, operations=operations),
            ResBlock(256, 64, device=device, dtype=dtype, operations=operations),
            operations.Conv2d(256, 24, 3, 1, 1, device=device, dtype=dtype))

    def forward(self, ft, f0, f1, flow0, flow1, mask, img0, img1):
        dtype = ft.dtype
        B = flow0.shape[0]
        flow0 = 4.0 * resize(flow0, 4.0)
        flow1 = 4.0 * resize(flow1, 4.0)
        mask = resize(mask, 4.0)
        x = _decoder_input([
            resize(ft, 4.0), warp(f0, flow0).to(dtype), warp(f1, flow1).to(dtype), flow0.to(dtype), flow1.to(dtype), mask,
            img0.expand(B, -1, -1, -1), img1.expand(B, -1, -1, -1), warp(img0, flow0).to(dtype), warp(img1, flow1).to(dtype)])
        # Release the full-resolution input as soon as the first layer finishes.
        for layer in self.convblock:
            x = layer(x)
        delta_flow0, delta_flow1, delta_mask, img_res = x.split([6, 6, 3, 9], dim=1)
        return flow0.repeat(1, 3, 1, 1) + delta_flow0, flow1.repeat(1, 3, 1, 1) + delta_flow1, torch.sigmoid(mask + delta_mask), img_res


class HypoNet(nn.Module):
    """Coordinate MLP with weight-normalized layers and sine activations, applied per pixel."""
    def __init__(self, device=None, dtype=None):
        super().__init__()
        dims = (35, 128, 128, 128, 128, 2)
        # each parameter stacks the weight [fan_in, fan_out] on top of a bias row
        self.params_dict = nn.ParameterDict({
            f"linear_wb{i}": nn.Parameter(torch.empty(dims[i] + 1, dims[i + 1], device=device, dtype=dtype)) for i in range(5)})

    def forward(self, x):
        for i in range(5):
            wb = comfy.model_management.cast_to(self.params_dict[f"linear_wb{i}"], x.dtype, x.device)
            x = F.conv2d(x, F.normalize(wb[:-1], dim=0).t()[:, :, None, None], wb[-1])
            if i < 4:
                x = torch.sin(x)
        return x + 0.5


class GIMMVFI(nn.Module):
    def __init__(self, device=None, dtype=None, operations=ops):
        super().__init__()
        self.flow_estimator = RAFT(device=device, dtype=dtype, operations=operations)

        self.amt_last_cproj = operations.Conv2d(128, 256, 1, device=device, dtype=dtype)
        self.amt_second_last_cproj = operations.Conv2d(96, 128, 1, device=device, dtype=dtype)
        self.amt_fproj = operations.Conv2d(256, 256, 1, device=device, dtype=dtype)
        self.amt_init_decoder = InitDecoder(device=device, dtype=dtype, operations=operations)
        self.amt_final_decoder = FinalDecoder(device=device, dtype=dtype, operations=operations)
        self.amt_update4_low = UpdateBlock(half_res=True, device=device, dtype=dtype, operations=operations)
        self.amt_update4_high = UpdateBlock(half_res=False, device=device, dtype=dtype, operations=operations)
        self.amt_comb_block = nn.Sequential(
            operations.Conv2d(9, 18, 7, 1, 3, device=device, dtype=dtype),
            PReLU(18, device=device, dtype=dtype),
            operations.Conv2d(18, 3, 7, 1, 3, device=device, dtype=dtype))

        self.g_filter = nn.Parameter(torch.empty(1, 1, 1, 3, 3, device=device, dtype=dtype), requires_grad=False)
        self.alpha_v = nn.Parameter(torch.empty(1, device=device, dtype=dtype))
        self.alpha_fe = nn.Parameter(torch.empty(1, device=device, dtype=dtype))

        self.cnn_encoder = nn.Sequential(
            operations.Conv2d(2, 16, 3, 1, 1, device=device, dtype=dtype),
            operations.Conv2d(16, 32, 3, 1, 1, device=device, dtype=dtype),
            nn.LeakyReLU(0.1),
            LateralBlock(32, device=device, dtype=dtype, operations=operations),
            LateralBlock(32, device=device, dtype=dtype, operations=operations),
            LateralBlock(32, device=device, dtype=dtype, operations=operations),
            nn.LeakyReLU(0.1),
            operations.Conv2d(32, 16, 3, 1, 1, padding_mode="reflect", device=device, dtype=dtype))
        self.res_conv = nn.Sequential(
            operations.Conv2d(64, 32, 3, 1, 1, device=device, dtype=dtype),
            operations.Conv2d(32, 64, 3, 1, 1, device=device, dtype=dtype),
            nn.LeakyReLU(0.1),
            LateralBlock(64, device=device, dtype=dtype, operations=operations),
            nn.LeakyReLU(0.1),
            operations.Conv2d(64, 32, 3, 1, 1, padding_mode="reflect", device=device, dtype=dtype))
        self.hyponet = HypoNet(device=device, dtype=dtype)

    def get_dtype(self):
        return self.amt_fproj.weight.dtype

    def memory_used_forward(self, flow_shape, out_shape, dtype):
        """Measured peak for one pair: two float32 all-pairs correlation pyramids at 1/8 flow resolution plus activations."""
        flow_pixels = flow_shape[0] * flow_shape[1]
        corr = 2.67 * 4 * (flow_pixels / 64) ** 2
        return corr + flow_pixels * (1400 + 1500 * dtype.itemsize) + out_shape[0] * out_shape[1] * 150

    def encode_frame(self, img):
        """Everything that depends on a single frame. img is [1, 3, h, w] in [-1, 1] at flow resolution."""
        fmap, _, _ = self.flow_estimator.fnet(img)
        context, feat4, feat8 = self.flow_estimator.cnet(img)
        net, inp = context.chunk(2, dim=1)
        return {
            "img": img,
            "img4": resize(img, 0.25),
            "fmap": fmap,
            "net": torch.tanh(net),
            "inp": torch.relu(inp),
            "fproj": self.amt_fproj(fmap),
            "feat4": self.amt_init_decoder.upsample(self.amt_last_cproj(feat8)),
            "feat1": self.amt_final_decoder.upsample(self.amt_second_last_cproj(feat4)),
        }

    def splat_weights(self, flows):
        """Splatting importance from flow variance and forward/backward consistency. flows is [2, 2, H, W] (0->1, 1->0)."""
        g_filter, alpha_fe, alpha_v = (comfy.model_management.cast_to(p, flows.dtype, flows.device) for p in (self.g_filter, self.alpha_fe, self.alpha_v))
        g_filter = g_filter.reshape(1, 1, 3, 3).expand(4, -1, -1, -1)
        blurred = F.conv2d(F.pad(torch.cat([flows ** 2, flows], dim=1), (1, 1, 1, 1), mode="reflect"), g_filter, groups=4)
        var = (blurred[:, :2] - blurred[:, 2:] ** 2).clamp_min(1e-9).sqrt().mean(1, keepdim=True)
        err = (flows + warp(flows.flip(0), flows)).abs().mean(1, keepdim=True)
        return 1 / (1 + err * alpha_fe) + 1 / (1 + var * alpha_v)

    def encode_pair(self, enc0, enc1, iters=20):
        """Everything that depends on a frame pair but not on the timestep."""
        dtype = enc0["fmap"].dtype
        pyramids = corr_pyramids(enc0["fmap"], enc1["fmap"])
        flows = self.flow_estimator(pyramids, torch.cat([enc0["net"], enc1["net"]]), torch.cat([enc0["inp"], enc1["inp"]]), iters)
        del pyramids
        flow_max = flows.abs().max()
        # Zero motion maps to the midpoint. Keep the original zero for decoding.
        divisor = torch.where(flow_max == 0, 1.0, flow_max)
        normalized = (torch.cat([flows[:1], -flows[1:]]) / divisor + 1.0) / 2.0
        latents = self.cnn_encoder(normalized.to(dtype))
        weights = self.splat_weights(flows)
        return {
            "flows": flows,
            "flow_max": flow_max,
            "latents": latents,
            "splat_in": torch.cat([latents.float() * weights, weights], dim=1),
            "pyramids": corr_pyramids(enc0["fproj"], enc1["fproj"]),
        }

    def forward(self, enc0, enc1, pair, t, img0, img1):
        """Frames at timesteps t [B] (float32, strictly between 0 and 1). img0/img1 are the output-resolution frames in [-1, 1]."""
        dtype = enc0["fmap"].dtype
        B = t.shape[0]
        t = t.reshape(B, 1, 1, 1)
        flows = pair["flows"]
        H, W = flows.shape[-2:]

        # motion latent at t: forward-splat both flow encodings to t, then decode a flow with the coordinate MLP
        splatted = splat(pair["splat_in"].repeat_interleave(B, dim=0), torch.cat([flows[:1] * t, flows[1:] * (1.0 - t)]))
        norm = splatted[:, -1:]
        splatted = splatted[:, :-1] / torch.where(norm == 0, 1.0, norm)
        latent = torch.cat([splatted[:B], splatted[B:]], dim=1)
        latents = pair["latents"].reshape(1, 32, H, W).expand(B, -1, -1, -1)
        latent = latent + self.res_conv(torch.cat([latents, latent.to(dtype)], dim=1))
        ys = ((2 * torch.arange(H, device=t.device, dtype=torch.float32) + 1) / H - 1).reshape(1, 1, H, 1)
        xs = ((2 * torch.arange(W, device=t.device, dtype=torch.float32) + 1) / W - 1).reshape(1, 1, 1, W)
        coords = torch.cat([latent, t.expand(B, 1, H, W), ys.expand(B, 1, H, W), xs.expand(B, 1, H, W)], dim=1)
        flow_t = (self.hyponet(coords) * 2.0 - 1.0) * pair["flow_max"]

        # 1/4 scale
        flow0 = 0.25 * resize(flow_t * -t, 0.25)
        flow1 = 0.25 * resize(flow_t * (1.0 - t), 0.25)
        flow0, flow1, mask, ft = self.amt_init_decoder(enc0["feat4"], enc1["feat4"], flow0, flow1, enc0["img4"], enc1["img4"])

        coords = coords_grid(H // 8, W // 8, t.device)
        flow0_8 = 0.5 * resize(flow0, 0.5)
        flow1_8 = 0.5 * resize(flow1, 0.5)
        corr = torch.cat([
            corr_lookup(pair["pyramids"][0], coords + flow1_8 / (1.0 - t)),
            corr_lookup(pair["pyramids"][1], coords + flow0_8 / t)], dim=1).to(dtype)
        delta_ft, delta_flow = self.amt_update4_low(ft, torch.cat([flow0_8, flow1_8], dim=1).to(dtype), corr)
        flow0 = flow0 + delta_flow[:, :2]
        flow1 = flow1 + delta_flow[:, 2:]
        ft = ft + delta_ft

        delta_ft, delta_flow = self.amt_update4_high(ft, torch.cat([flow0, flow1], dim=1).to(dtype), resize(corr, 2.0))
        flow0 = flow0 + delta_flow[:, :2]
        flow1 = flow1 + delta_flow[:, 2:]
        ft = ft + delta_ft

        # full flow resolution
        flow0, flow1, mask, img_res = self.amt_final_decoder(ft, enc0["feat1"], enc1["feat1"], flow0, flow1, mask, enc0["img"], enc1["img"])

        out_h, out_w = img0.shape[-2:]
        if (out_h, out_w) != (H, W):
            flow0 = F.interpolate(flow0, size=(out_h, out_w), mode="bilinear", align_corners=False)
            flow1 = F.interpolate(flow1, size=(out_h, out_w), mode="bilinear", align_corners=False)
            for flow in (flow0, flow1):
                flow[:, 0::2] *= out_w / W
                flow[:, 1::2] *= out_h / H
            mask = F.interpolate(mask, size=(out_h, out_w), mode="bilinear", align_corners=False)
            img_res = F.interpolate(img_res, size=(out_h, out_w), mode="bilinear", align_corners=False)

        # blend the three flow hypotheses
        mask = mask.float().reshape(B * 3, 1, out_h, out_w)
        warped = torch.lerp(warp(img1, flow1.reshape(B * 3, 2, out_h, out_w)), warp(img0, flow0.reshape(B * 3, 2, out_h, out_w)), mask)
        warped = (warped + img_res.float().reshape(B * 3, 3, out_h, out_w)).reshape(B, 9, out_h, out_w)
        out = warped.reshape(B, 3, 3, out_h, out_w).mean(1) + self.amt_comb_block(warped.to(dtype))
        return ((out + 1.0) / 2.0).clamp(0.0, 1.0)
