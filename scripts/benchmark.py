"""Benchmark one installed VFI node on a repeated clip. See README for examples."""
import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parent.parent), str(ROOT.parent)]
nodes = importlib.import_module(f"{ROOT.name}.nodes")


def frames(args):
    count = args.pairs * args.multiplier + 1
    size = (args.height, args.width)
    if args.video is None:
        texture = torch.rand((1, 3, 48, 64), generator=torch.Generator().manual_seed(42))
        image = F.interpolate(texture, size, mode="bilinear")[0].movedim(0, -1)
        return torch.stack([image.roll((i, 3 * i), (0, 1)) for i in range(count)])
    import av

    images = []
    with av.open(str(args.video)) as video:
        for i, frame in enumerate(video.decode(video=0)):
            if i < args.start:
                continue
            rgb = frame.to_ndarray(format="rgb24", width=args.width, height=args.height)
            images.append(torch.from_numpy(rgb))
            if len(images) == count:
                return torch.stack(images).float().div_(255)
    raise ValueError(f"Need {count} consecutive frames, found {len(images)}")


def quality(output, reference, multiplier):
    if output.shape != reference.shape or not output.isfinite().all():
        raise ValueError("Unexpected output shape or non-finite pixels")
    torch.testing.assert_close(output[::multiplier], reference[::multiplier].to(output.dtype), atol=0, rtol=0)
    mse, ssim = [], []
    for i in range(len(output)):
        if i % multiplier == 0:
            continue
        x, y = output[i].float().movedim(-1, 0), reference[i].movedim(-1, 0)
        mse.append((x - y).square().mean().item())
        # Local RGB SSIM with uniform 8x8 windows and population moments.
        a, b, xx, yy, xy = F.avg_pool2d(torch.stack([x, y, x*x, y*y, x*y]), 8, stride=4)
        luminance = (2*a*b + 0.01**2) / (a*a + b*b + 0.01**2)
        contrast = (2*(xy - a*b) + 0.03**2) / (xx - a*a + yy - b*b + 0.03**2)
        ssim.append((luminance * contrast).mean().item())
    error = statistics.mean(mse)
    return -10 * math.log10(error) if error else "inf", statistics.mean(ssim)


@torch.inference_mode()
def benchmark(args):
    reference = frames(args)
    images = reference[::args.multiplier].contiguous()
    if args.model == "gimm":
        loader, node = nodes.GIMMVFILoader, nodes.GIMMVFIInterpolate
        folder, name = "gimm_vfi", next(iter(nodes.DOWNLOADABLE))
        param = args.flow_scale
    else:
        loader, node = nodes.BiMVFILoader, nodes.BiMVFIInterpolate
        folder, name = "bim_vfi", "bim_vfi.safetensors"
        param = args.pyramid_levels
    path = nodes.folder_paths.get_full_path_or_raise(folder, name)
    model = loader.execute(name)[0]
    device = model.load_device
    cuda = device.type == "cuda"
    if not cuda and device.type != "cpu":
        raise ValueError("This benchmark supports CUDA and CPU timing only")

    options = {"cache_features": True} if args.cache_features else {}

    def run():
        return node.execute(model, images, args.multiplier, param, args.compile, **options)[0]

    for _ in range(args.warmup):
        run()
    samples, peaks = [], []
    for i in range(args.runs):
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            baseline = torch.cuda.memory_allocated(device)
        start = time.perf_counter()
        output = run()
        if cuda:
            torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - start) * 1000)
        if cuda:
            peaks.append(torch.cuda.max_memory_allocated(device) - baseline)
        if i == 0:
            cpu = output.cpu()
            psnr, ssim = quality(cpu, reference, args.multiplier)
            # Compare frame-to-frame changes, including transitions to source frames.
            temporal_mae = statistics.mean(
                ((cpu[j].float() - cpu[j-1].float()) - (reference[j] - reference[j-1])).abs().mean().item()
                for j in range(1, len(cpu)))
            del cpu
        del output
    return dict(config=vars(args), torch=torch.__version__, device=torch.cuda.get_device_name(device) if cuda else str(device),
                dtype=str(model.model_dtype()), weights_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                frames_sha256=hashlib.sha256(reference.contiguous().numpy().tobytes()).hexdigest(),
                node_ms=samples, median_ms_per_insert=statistics.median(samples) / (args.pairs * (args.multiplier - 1)),
                peak_extra_mib=max(peaks) / 2**20 if cuda else None, psnr_db=psnr, ssim=ssim,
                temporal_mae=temporal_mae)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["bim", "gimm"])
    parser.add_argument("--video")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--cache-features", action="store_true", help="BiM only: reuse independently normalized frame features")
    parser.add_argument("--flow-scale", type=float, default=1.0)
    parser.add_argument("--pyramid-levels", type=int, choices=range(8), default=0)
    for key, default in dict(width=768, height=576, start=0, pairs=2, multiplier=2, warmup=1, runs=5).items():
        parser.add_argument("--" + key, type=int, default=default)
    args = parser.parse_args()
    if args.cache_features and args.model != "bim":
        parser.error("--cache-features requires bim")
    if min(args.width, args.height) < 8 or min(args.pairs, args.warmup, args.runs) < 1 or args.start < 0:
        parser.error("Require dimensions >= 8, positive pairs/warmup/runs and nonnegative start")
    if not 2 <= args.multiplier <= 64 or not 0.1 <= args.flow_scale <= 1:
        parser.error("Require multiplier 2..64 and flow scale 0.1..1")
    print(json.dumps(benchmark(args), indent=2))
    nodes.model_management.unload_all_models()
