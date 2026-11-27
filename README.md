# ComfyUI-PCK-VFI

Video frame interpolation nodes for ComfyUI. Currently implements [GIMM-VFI](https://github.com/GSeanCDAT/GIMM-VFI) (RAFT variant) natively: pure PyTorch, no cupy, no extra dependencies.

## Nodes

- **Load GIMM-VFI Model**: loads a `gimmvfi_r_*` checkpoint from `models/interpolation/gimm-vfi`.
- **GIMM-VFI Interpolate**: inserts `multiplier - 1` frames between every pair of input frames.
  - `flow_scale`: resolution scale for motion estimation. Frames are always synthesized at full resolution. Lower values are much faster and use far less memory for a small quality loss (e.g. 0.5 for 1080p). It is lowered automatically when a frame pair would not fit in memory.

## Model

Place `gimmvfi_r_arb_lpips_fp32.safetensors` from [Kijai/GIMM-VFI_safetensors](https://huggingface.co/Kijai/GIMM-VFI_safetensors) in `ComfyUI/models/interpolation/gimm-vfi`. Nothing is downloaded automatically.

The flow estimator fine-tuned with GIMM-VFI is bundled in that checkpoint and is the one used here, as in the original repository. The separate `raft-things` file is not needed. The FlowFormer variant (`gimmvfi_f_*`) is not supported.

## Notes

- Runs in fp16 where ComfyUI considers it safe, with flow, warping and correlation math kept in float32.
- Works on any torch device and with ComfyUI's low VRAM modes.
- Memory is dominated by the all-pairs correlation volume, which grows with the square of the flow resolution: roughly 5.5 GB at 720p and 9 GB at 1080p with `flow_scale` 1.0 (automatically reduced to ~0.8 on a 16 GB card), 2.8 GB at 1080p with `flow_scale` 0.5.

## License

The model code is derived from GIMM-VFI and is under the S-Lab License 1.0 (non-commercial), see `LICENSE`. RAFT is BSD 3-Clause.
