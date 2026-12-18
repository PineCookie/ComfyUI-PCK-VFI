# ComfyUI-PCK-VFI

Video frame interpolation nodes for ComfyUI, implemented natively: pure PyTorch, no cupy, no extra dependencies.

- [GIMM-VFI](https://github.com/GSeanCDAT/GIMM-VFI) (NeurIPS 2024, RAFT variant)
- [BiM-VFI](https://github.com/KAIST-VICLab/BiM-VFI) (CVPR 2025)

**Non-commercial use only.** GIMM-VFI is under the S-Lab License 1.0; BiM-VFI's code and checkpoint are for research and education only. See [License](#license).

Which model works best depends on the footage. In our tests on two clips, GIMM-VFI, BiM-VFI and ComfyUI's built-in FILM were within a few tenths of a dB of each other, and each won somewhere. Try them on your own clips.

## Quick start

Install the plugin under `ComfyUI/custom_nodes` and restart ComfyUI. Connect a model loader to its matching interpolation node and supply a batch of RGB images in playback order. Run the workflow to download the selected default model if needed. See [Models](#models) for offline setup.

With at least two input frames, the output contains `(input_frames - 1) × multiplier + 1` frames, including the originals. Set the video encoder's frame rate to the input frame rate times the multiplier to preserve the timing between original frames. Keep the input rate for slow motion. The full output batch is allocated at once, so long clips can require substantial system memory.

## Nodes

- **Load GIMM-VFI Model**: loads a `gimmvfi_r_*` checkpoint from `models/interpolation/gimm-vfi`.
- **GIMM-VFI Interpolate**: inserts `multiplier - 1` frames between every pair of input frames.
  - `flow_scale`: resolution scale for motion estimation. Frames are always synthesized at full resolution. Lower values are much faster and use far less memory for a small quality loss (e.g. 0.5 for 1080p). It is lowered automatically when a frame pair would not fit in memory.
  - `torch_compile` (advanced, off by default) requires Triton. In our tests, inference was about 25–30% faster after warmup. Each new resolution requires compilation, so longer clips benefit most.
- **Load BiM-VFI Model**: loads a BiM-VFI checkpoint from `models/interpolation/bim-vfi` and can download and convert the official model on first use.
- **BiM-VFI Interpolate**: inserts `multiplier - 1` frames between every pair of input frames.
  - `pyramid_levels` (advanced): coarse-to-fine levels for motion estimation. 0 picks it from the frame height like the original (5 below 1080p, 6 from 1080p, 7 from 2160p). More levels handle larger motion but are slower.
  - `torch_compile` (advanced, off by default) roughly doubled inference speed in our tests after warmup. Changing the resolution or `pyramid_levels` triggers recompilation.
  - `cache_features` (advanced, off by default) encodes each input frame once and reuses its features for the next pair within the same run. It helps most on longer clips at ×2. A single pair has no features to reuse. The default normalizes each pair jointly. Caching normalizes each frame independently and interpolates the mean and standard deviation across time, so brightness and motion can change. Check fades and fast motion when comparing the two modes.

## Models

### GIMM-VFI

The loader always offers `gimmvfi_r_arb_lpips_fp32.safetensors`. If it is selected and not in `ComfyUI/models/interpolation/gimm-vfi`, running the loader downloads it there from [Kijai/GIMM-VFI_safetensors](https://huggingface.co/Kijai/GIMM-VFI_safetensors) (79 MB) and checks its SHA-256. You can also place the file there yourself.

The flow estimator fine-tuned with GIMM-VFI is bundled in that checkpoint and is the one used here, as in the original repository. The separate `raft-things` file is not needed. The FlowFormer variant (`gimmvfi_f_*`) is not supported.

### BiM-VFI

Select `bim_vfi.safetensors` and run **Load BiM-VFI Model**. The loader first checks `ComfyUI/models/interpolation/bim-vfi` for the converted weights (28 MB). If missing, it converts a local `bim_vfi.pth` or downloads the [official checkpoint](https://github.com/KAIST-VICLab/BiM-VFI#pretrained-model) from Google Drive (83 MB) and converts it locally. Only the converted file is saved. An existing local `.pth` is left untouched.

If Google Drive blocks automatic downloads, place the official `bim_vfi.pth` in the same directory and run the loader again. For offline installation, you can also convert it manually using ComfyUI's Python.

```sh
python custom_nodes/ComfyUI-PCK-VFI/scripts/convert_bim_vfi.py bim_vfi.pth models/interpolation/bim-vfi/bim_vfi.safetensors
```

Both conversion paths require PyTorch 2.6 or newer. They verify the official training checkpoint's SHA-256 (`510cbcb07a7f8fcb17b4da241bbee2a6e20a8eb9bb423cf4df4815b7cd6d1cc0`) before loading with `weights_only=True` and substitute inert placeholders for scheduler objects.

## Notes

- Runs in fp16 where ComfyUI considers it safe. Flow and warping use float32. BiM-VFI uses bfloat16 where supported or float32 for local correlations and the following motion estimation blocks to avoid overflow on sparse frames. The final convolution before normalization and the normalization itself use float32.
- Supports ComfyUI's low VRAM modes and CPU inference.
- Approximate VRAM usage in fp16
  - GIMM-VFI uses about 4.1 GiB of additional VRAM at 720p with `flow_scale` 1.0 and 2.0 GiB at 1080p with `flow_scale` 0.5 (×2 interpolation after warmup, compilation off). Lowering `flow_scale` reduces memory use because the correlation volume grows with the square of the pixel count at flow resolution.
  - BiM-VFI grows linearly with the frame size: about 1.2 GB at 720p, 2.7 GB at 1080p and 11 GB at 4K.

## Tests and benchmarks

Run from the plugin directory with ComfyUI's Python. CUDA-specific tests are skipped when CUDA is unavailable. BiM inference tests also need the converted checkpoint. Benchmarks require the default local weights and do not download them.

```sh
python -m unittest discover -s tests -v
python scripts/benchmark.py bim
python scripts/benchmark.py bim --pairs 5 --cache-features
python scripts/benchmark.py gimm
python scripts/benchmark.py gimm --video clip.mp4 --start 20 --width 1920 --height 1080 --flow-scale 0.5 --pairs 2 --multiplier 2
```

Without a video, the benchmark uses a seeded moving texture. With a video, it resizes consecutive frames to the requested size. Every `multiplier`-th frame is an input. The others are references for RGB PSNR (pooled MSE) and mean RGB SSIM (8×8 uniform windows, stride 4). Use the same input hash, dimensions, start, pairs and multiplier for comparisons.

The JSON report includes synchronized node times after warmup, median time per inserted frame and peak extra CUDA allocation above the warm baseline. Timing includes frame transfers and excludes decoding, initial model loading and scoring. Defaults are one warmup and five measured runs. Use `--compile` to measure warm compiled inference. GIMM may reduce the requested flow scale on low-memory devices, so check the warning log.

For BiM-VFI, compare the same command with and without `--cache-features`. The `temporal_mae` metric measures the mean absolute difference between output and reference frame-to-frame RGB changes, using pixel values in [0, 1]. Lower values indicate closer agreement with the reference.

## License

- GIMM-VFI: S-Lab License 1.0, see `LICENSE`. Redistribution and use are permitted for non-commercial purposes only; contact the GIMM-VFI authors for commercial use.
- BiM-VFI: the original code and checkpoint "can be freely used for research and education only"; commercial use needs formal permission from Prof. Munchurl Kim (KAIST).

Notices for GIMM-VFI, BiM-VFI, AMT (CC BY-NC 4.0) and RAFT (BSD 3-Clause) are in `THIRD_PARTY_NOTICES.md`.
