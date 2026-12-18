import hashlib
import logging
import os

import requests
import torch
import torch.nn.functional as F
from tqdm import tqdm
from typing_extensions import override

import comfy.model_patcher
import comfy.storage
import comfy.utils
import folder_paths
from comfy import model_management
from comfy.ldm.common_dit import pad_to_patch_size
from comfy_api.latest import ComfyExtension, io

from .bim_vfi.model import BiMVFI
from .gimm_vfi.model import GIMMVFI

folder_paths.folder_names_and_paths["gimm_vfi"] = ([os.path.join(folder_paths.models_dir, "interpolation", "gimm-vfi")], folder_paths.supported_pt_extensions)
folder_paths.folder_names_and_paths["bim_vfi"] = ([os.path.join(folder_paths.models_dir, "interpolation", "bim-vfi")], folder_paths.supported_pt_extensions)

GIMMVFIModel = io.Custom("GIMM_VFI_MODEL")
BiMVFIModel = io.Custom("BIM_VFI_MODEL")

# checkpoints that can be downloaded when selected but missing, with their sha256
DOWNLOADABLE = {
    "gimmvfi_r_arb_lpips_fp32.safetensors": "897b892e7ee481f2e5c09e59661b645abbd6c9aba9c0c01346bbe31aa569e277",
}
DOWNLOAD_URL = "https://huggingface.co/Kijai/GIMM-VFI_safetensors/resolve/main/"


def download_model(name):
    path = os.path.join(folder_paths.get_folder_paths("gimm_vfi")[0], name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    logging.info(f"GIMM-VFI: downloading {name} to {path}")
    sha = hashlib.sha256()
    part = path + ".part"
    with requests.get(DOWNLOAD_URL + name, stream=True, timeout=60) as r:
        r.raise_for_status()
        pbar = comfy.utils.ProgressBar(int(r.headers.get("content-length", 0)) or None)
        with open(part, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                sha.update(chunk)
                pbar.update(len(chunk))
    if sha.hexdigest() != DOWNLOADABLE[name]:
        os.remove(part)
        raise RuntimeError(f"GIMM-VFI: checksum mismatch for downloaded {name}, the file was discarded.")
    os.replace(part, path)
    return path


class GIMMVFILoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GIMMVFILoaderPCK",
            display_name="Load GIMM-VFI Model",
            category="PCK-VFI",
            inputs=[
                io.Combo.Input("model_name", options=sorted({f for f in folder_paths.get_filename_list("gimm_vfi") if os.path.basename(f).startswith("gimmvfi_r")} | DOWNLOADABLE.keys()),
                               tooltip="GIMM-VFI-R checkpoint (gimmvfi_r_*) from models/interpolation/gimm-vfi. If gimmvfi_r_arb_lpips_fp32.safetensors is selected and missing, it is downloaded from huggingface.co/Kijai/GIMM-VFI_safetensors. The flow estimator bundled in the checkpoint is used, no separate RAFT file is needed."),
            ],
            outputs=[
                GIMMVFIModel.Output(),
            ],
        )

    @classmethod
    def execute(cls, model_name) -> io.NodeOutput:
        model_path = folder_paths.get_full_path("gimm_vfi", model_name)
        if model_path is None:
            if model_name not in DOWNLOADABLE:
                raise FileNotFoundError(f"GIMM-VFI model not found: {model_name}")
            model_path = download_model(model_name)
        sd = comfy.utils.load_torch_file(model_path, safe_load=True)
        if "amt_fproj.weight" not in sd:
            raise ValueError("Not a GIMM-VFI-R checkpoint. Only the RAFT variant (gimmvfi_r_*) is supported.")
        # each downsample norm is stored a second time under norm3
        sd = {k: v for k, v in sd.items() if ".norm3." not in k}

        model = GIMMVFI()
        model.load_state_dict(sd)
        dtype = torch.float16 if model_management.should_use_fp16(model_management.get_torch_device()) else torch.float32
        model.eval().to(dtype)
        patcher = comfy.model_patcher.CoreModelPatcher(
            model,
            load_device=model_management.get_torch_device(),
            offload_device=model_management.unet_offload_device(),
            fast_disk=comfy.storage.state_dict_fast_disk(sd),
        )
        return io.NodeOutput(patcher)


class GIMMVFIInterpolate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GIMMVFIInterpolatePCK",
            display_name="GIMM-VFI Interpolate",
            category="PCK-VFI",
            search_aliases=["gimm", "frame interpolation", "slow motion", "interpolate frames", "vfi"],
            inputs=[
                GIMMVFIModel.Input("model"),
                io.Image.Input("images"),
                io.Int.Input("multiplier", default=2, min=2, max=64),
                io.Float.Input("flow_scale", default=1.0, min=0.1, max=1.0, step=0.05,
                               tooltip="Resolution scale used for motion estimation, frames are always synthesized at full resolution. Lower is much faster and lighter on memory for a small quality loss, e.g. 0.5 for 1080p. Lowered automatically when a frame pair would not fit in memory."),
                io.Boolean.Input("torch_compile", default=False, advanced=True,
                                 tooltip="Compile the model with torch.compile (needs Triton). About 25-30% faster, but the first run at each new resolution spends 30-90 s compiling, so it only pays off for long clips."),
            ],
            outputs=[
                io.Image.Output(),
            ],
        )

    @classmethod
    def execute(cls, model, images, multiplier, flow_scale, torch_compile=False) -> io.NodeOutput:
        num_frames, H, W = images.shape[:3]
        if num_frames < 2:
            return io.NodeOutput(images)

        device = model.load_device
        dtype = model.model_dtype()
        gimm = model.model

        pad_h, pad_w = -(-H // 32) * 32, -(-W // 32) * 32
        # the correlation volume grows with the square of the flow resolution, shrink it until a pair fits on the device
        memory_budget = model_management.get_total_memory(device) * 0.85
        scale = flow_scale
        while True:
            # the coarsest correlation level needs at least 2 pixels, which is 128 at flow resolution
            flow_h = max(128, round(pad_h * scale / 32) * 32)
            flow_w = max(128, round(pad_w * scale / 32) * 32)
            memory_required = gimm.memory_used_forward((flow_h, flow_w), (pad_h, pad_w), dtype)
            if memory_required <= memory_budget or scale < 0.1:
                break
            scale *= 0.9
        if scale != flow_scale:
            logging.warning(f"GIMM-VFI: flow_scale lowered from {flow_scale} to {scale:.2f} to fit in memory.")
        model_management.load_models_gpu([model], memory_required=memory_required)

        def prepare_frame(idx):
            full = images[idx:idx + 1].movedim(-1, 1).to(device=device, dtype=torch.float32) * 2.0 - 1.0
            full = pad_to_patch_size(full, (32, 32), padding_mode="replicate")
            low = full
            if (flow_h, flow_w) != (pad_h, pad_w):
                low = F.interpolate(full, size=(flow_h, flow_w), mode="bilinear", align_corners=False)
            return full, gimm.encode_frame(low.to(dtype))

        total_pairs = num_frames - 1
        total_steps = total_pairs * (multiplier - 1)
        pbar = comfy.utils.ProgressBar(total_steps)
        tqdm_bar = tqdm(total=total_steps, desc="GIMM-VFI")

        timesteps = (torch.arange(1, multiplier, device=device, dtype=torch.float32) / multiplier).split(1)
        result = torch.empty((total_pairs * multiplier + 1, H, W, 3), dtype=model_management.intermediate_dtype(), device=model_management.intermediate_device())
        result[0] = images[0]
        out_idx = 1
        encode_pair, synthesize = gimm.encode_pair, gimm.forward
        if torch_compile:
            encode_pair = torch.compile(encode_pair, dynamic=False)
            synthesize = torch.compile(synthesize, dynamic=False)

        try:
            # frame features are shared by the two pairs a frame belongs to
            full0, enc0 = prepare_frame(0)
            for i in range(total_pairs):
                full1, enc1 = prepare_frame(i + 1)
                pair = encode_pair(enc0, enc1)
                for t in timesteps:
                    result[out_idx] = synthesize(enc0, enc1, pair, t, full0, full1)[0, :, :H, :W].movedim(0, -1)
                    out_idx += 1
                    pbar.update(1)
                    tqdm_bar.update(1)
                del pair
                result[out_idx] = images[i + 1]
                out_idx += 1
                full0, enc0 = full1, enc1
        finally:
            tqdm_bar.close()

        return io.NodeOutput(result)


class BiMVFILoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BiMVFILoaderPCK",
            display_name="Load BiM-VFI Model",
            category="PCK-VFI",
            inputs=[
                io.Combo.Input("model_name", options=folder_paths.get_filename_list("bim_vfi"),
                               tooltip="BiM-VFI checkpoint from models/interpolation/bim-vfi, converted from the official bim_vfi.pth with scripts/convert_bim_vfi.py."),
            ],
            outputs=[
                BiMVFIModel.Output(),
            ],
        )

    @classmethod
    def execute(cls, model_name) -> io.NodeOutput:
        sd = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("bim_vfi", model_name), safe_load=True)
        if "bimfn.conv0.0.weight" not in sd:
            raise ValueError("Not a BiM-VFI checkpoint. Convert the official bim_vfi.pth with scripts/convert_bim_vfi.py.")
        model = BiMVFI()
        model.load_state_dict(sd)
        dtype = torch.float16 if model_management.should_use_fp16(model_management.get_torch_device()) else torch.float32
        if dtype == torch.float16 and model_management.should_use_bf16(model_management.get_torch_device()):
            model.bimfn.correlation_dtype = torch.bfloat16
        model.eval().to(dtype)
        patcher = comfy.model_patcher.CoreModelPatcher(
            model,
            load_device=model_management.get_torch_device(),
            offload_device=model_management.unet_offload_device(),
            fast_disk=comfy.storage.state_dict_fast_disk(sd),
        )
        return io.NodeOutput(patcher)


class BiMVFIInterpolate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BiMVFIInterpolatePCK",
            display_name="BiM-VFI Interpolate",
            category="PCK-VFI",
            search_aliases=["bim", "frame interpolation", "slow motion", "interpolate frames", "vfi"],
            inputs=[
                BiMVFIModel.Input("model"),
                io.Image.Input("images"),
                io.Int.Input("multiplier", default=2, min=2, max=64),
                io.Int.Input("pyramid_levels", default=0, min=0, max=7, advanced=True,
                             tooltip="Coarse-to-fine levels used for motion estimation. 0 picks it from the frame height like the original: 5 below 1080p, 6 from 1080p, 7 from 2160p. More levels handle larger motion but are slower."),
                io.Boolean.Input("torch_compile", default=False, advanced=True,
                                 tooltip="Compile the model with torch.compile (needs Triton). About twice as fast per frame, but the first run at each new resolution or pyramid_levels value spends several minutes compiling, so it only pays off for long clips."),
            ],
            outputs=[
                io.Image.Output(),
            ],
        )

    @classmethod
    def execute(cls, model, images, multiplier, pyramid_levels=0, torch_compile=False) -> io.NodeOutput:
        num_frames, H, W = images.shape[:3]
        if num_frames < 2:
            return io.NodeOutput(images)

        device = model.load_device
        bim = model.model
        if pyramid_levels == 0:
            pyramid_levels = 7 if H >= 2160 else 6 if H >= 1080 else 5
        model_management.load_models_gpu([model], memory_required=bim.memory_used_forward((H, W), model.model_dtype(), pyramid_levels))

        encode_pair, synthesize = bim.encode_pair, bim.forward
        if torch_compile:
            encode_pair = torch.compile(encode_pair, dynamic=False)
            synthesize = torch.compile(synthesize, dynamic=False)

        total_pairs = num_frames - 1
        total_steps = total_pairs * (multiplier - 1)
        pbar = comfy.utils.ProgressBar(total_steps)
        tqdm_bar = tqdm(total=total_steps, desc="BiM-VFI")

        timesteps = (torch.arange(1, multiplier, device=device, dtype=torch.float32) / multiplier).split(1)
        result = torch.empty((total_pairs * multiplier + 1, H, W, 3), dtype=model_management.intermediate_dtype(), device=model_management.intermediate_device())
        result[0] = images[0]
        out_idx = 1

        try:
            frame0 = images[0:1].movedim(-1, 1).to(device=device, dtype=torch.float32)
            for i in range(total_pairs):
                frame1 = images[i + 1:i + 2].movedim(-1, 1).to(device=device, dtype=torch.float32)
                pair = encode_pair(frame0, frame1, pyramid_levels)
                for t in timesteps:
                    result[out_idx] = synthesize(pair, t)[0].movedim(0, -1)
                    out_idx += 1
                    pbar.update(1)
                    tqdm_bar.update(1)
                del pair
                result[out_idx] = images[i + 1]
                out_idx += 1
                frame0 = frame1
        finally:
            tqdm_bar.close()

        return io.NodeOutput(result)


class PCKVFIExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            GIMMVFILoader,
            GIMMVFIInterpolate,
            BiMVFILoader,
            BiMVFIInterpolate,
        ]
