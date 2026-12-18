# ComfyUI-PCK-VFI

Video frame interpolation nodes for ComfyUI, implemented natively: pure PyTorch, no cupy, no extra dependencies.

- [GIMM-VFI](https://github.com/GSeanCDAT/GIMM-VFI) (NeurIPS 2024, RAFT variant)
- [BiM-VFI](https://github.com/KAIST-VICLab/BiM-VFI) (CVPR 2025)

**Non-commercial use only.** GIMM-VFI is under the S-Lab License 1.0; BiM-VFI's code and checkpoint are for research and education only. See [License](#license).

Which model works best depends on the footage. In our tests on two clips, GIMM-VFI, BiM-VFI and ComfyUI's built-in FILM were within a few tenths of a dB of each other, and each won somewhere. Try them on your own clips.

## Nodes

- **Load GIMM-VFI Model**: loads a `gimmvfi_r_*` checkpoint from `models/interpolation/gimm-vfi`.
- **GIMM-VFI Interpolate**: inserts `multiplier - 1` frames between every pair of input frames.
  - `flow_scale`: resolution scale for motion estimation. Frames are always synthesized at full resolution. Lower values are much faster and use far less memory for a small quality loss (e.g. 0.5 for 1080p). It is lowered automatically when a frame pair would not fit in memory.
  - `torch_compile` (advanced, off by default): compiles the model with `torch.compile` (needs Triton). About 25-30% faster, but the first run at each new resolution spends 30-90 s compiling, so it only pays off for long clips.
- **Load BiM-VFI Model**: loads a converted BiM-VFI checkpoint from `models/interpolation/bim-vfi`.
- **BiM-VFI Interpolate**: inserts `multiplier - 1` frames between every pair of input frames.
  - `pyramid_levels` (advanced): coarse-to-fine levels for motion estimation. 0 picks it from the frame height like the original (5 below 1080p, 6 from 1080p, 7 from 2160p). More levels handle larger motion but are slower.
  - `torch_compile` (advanced, off by default): about twice as fast per frame, but the first run at each new resolution or `pyramid_levels` value spends several minutes compiling.

## Models

### GIMM-VFI

The loader always offers `gimmvfi_r_arb_lpips_fp32.safetensors`. If it is selected and not in `ComfyUI/models/interpolation/gimm-vfi`, running the loader downloads it there from [Kijai/GIMM-VFI_safetensors](https://huggingface.co/Kijai/GIMM-VFI_safetensors) (79 MB) and checks its SHA-256. Nothing else is ever downloaded. You can also place the file there yourself.

The flow estimator fine-tuned with GIMM-VFI is bundled in that checkpoint and is the one used here, as in the original repository. The separate `raft-things` file is not needed. The FlowFormer variant (`gimmvfi_f_*`) is not supported.

### BiM-VFI

1. Download the official `bim_vfi.pth` from the link in the [BiM-VFI README](https://github.com/KAIST-VICLab/BiM-VFI#pretrained-model).
2. Convert it with ComfyUI's Python (PyTorch 2.6 or newer), which writes a weights-only `bim_vfi.safetensors` (28 MB):
   ```
   python custom_nodes/ComfyUI-PCK-VFI/scripts/convert_bim_vfi.py bim_vfi.pth models/interpolation/bim-vfi/bim_vfi.safetensors
   ```
   The converter accepts only the official training checkpoint (SHA-256 `510cbcb07a7f8fcb17b4da241bbee2a6e20a8eb9bb423cf4df4815b7cd6d1cc0`). It verifies the file before loading it with `weights_only=True` and substitutes inert placeholders for scheduler objects.

## Notes

- Runs in fp16 where ComfyUI considers it safe. Flow and warping use float32. BiM-VFI uses bfloat16 where supported or float32 for local correlations and the following motion estimation blocks to avoid overflow on sparse frames. The final convolution before normalization and the normalization itself use float32.
- Works with ComfyUI's low VRAM modes and on CPU. Only tested on an NVIDIA GPU and CPU.
- Rough memory guide from a 16 GB card in fp16:
  - GIMM-VFI is dominated by the all-pairs correlation volume, which grows with the square of the flow resolution: about 5.5 GB at 720p with `flow_scale` 1.0, about 3 GB at 1080p with `flow_scale` 0.5, and about 9 GB at 1080p with `flow_scale` 1.0 (where it was automatically reduced to about 0.8).
  - BiM-VFI grows linearly with the frame size: about 1.2 GB at 720p, 2.7 GB at 1080p and 11 GB at 4K.

## Tests and benchmarks

Run from the plugin directory with ComfyUI's Python. The sparse-frame regression needs CUDA and the converted BiM checkpoint. Benchmarks require the default local weights and do not download them.

```sh
python -m unittest discover -s tests -v
python scripts/benchmark.py bim
python scripts/benchmark.py gimm
python scripts/benchmark.py gimm --video clip.mp4 --start 20 --width 1920 --height 1080 --flow-scale 0.5 --pairs 2 --multiplier 2
```

Without a video, the benchmark uses a seeded moving texture. With a video, it resizes consecutive frames to the requested size. Every `multiplier`-th frame is an input. The others are references for RGB PSNR (pooled MSE) and mean RGB SSIM (8×8 uniform windows, stride 4). Use the same input hash, dimensions, start, pairs and multiplier for comparisons.

The JSON report includes synchronized node times after warmup, median time per inserted frame and peak extra CUDA allocation above the warm baseline. Timing includes frame transfers and excludes decoding, initial model loading and scoring. Defaults are one warmup and five measured runs. Use `--compile` to measure warm compiled inference. GIMM may reduce the requested flow scale on low-memory devices, so check the warning log.

## License

- GIMM-VFI: S-Lab License 1.0, see `LICENSE`. Redistribution and use are permitted for non-commercial purposes only; contact the GIMM-VFI authors for commercial use.
- BiM-VFI: the original code and checkpoint "can be freely used for research and education only"; commercial use needs formal permission from Prof. Munchurl Kim (KAIST).

Notices for GIMM-VFI, BiM-VFI, AMT (CC BY-NC 4.0) and RAFT (BSD 3-Clause) are in `THIRD_PARTY_NOTICES.md`.
